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
"""Gym adapter-owned model scaffolds for OSWorld.

The adapter owns model-specific prompting, history, parsing, and coordinate
projection while OSWorld continues to own ``DesktopEnv`` and task evaluation.
``OSWorldProtocolAgent`` shares rollout behavior across registered model
protocols. The existing ``NemotronV3NanoOmniAgent`` entrypoint keeps the Nano
Omni defaults; other runners select their own model protocol.

This module is intentionally named ``adapter_agents`` because the model-specific
scaffold is implemented by the Gym adapter rather than upstream OSWorld's
``mm_agents`` package. OSWorld's environment and evaluator remain unmodified.
"""

from __future__ import annotations

import ast
import base64
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Mapping, Tuple

from responses_api_agents.osworld_agent.history_policy import (
    HistoryPolicySpec,
    HistoryPolicyState,
    plan_history,
)
from responses_api_agents.osworld_agent.legacy_parser import (
    is_invalid_legacy_parse,
    normalize_vendor_parser_input,
    parse_response_to_cot_and_action,
)
from responses_api_agents.osworld_agent.model_protocol import OSWorldModelProtocol, ProtocolMessageContext
from responses_api_agents.osworld_agent.rollout_outcome import CONTEXT_LIMIT_STOP_REASON
from responses_api_agents.osworld_agent.runtime_errors import OSWorldModelTimeoutError
from responses_api_agents.osworld_agent.super35_protocol import SUPER35_PROTOCOL, SUPER35_PROTOCOL_ID


LOG = logging.getLogger("nemo_gym.osworld_agent.adapter_agents")


def _jsonable(value: Any) -> Any:
    """Convert parser details to JSON without changing rollout behavior."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _append_agent_io(event: Dict[str, Any]) -> None:
    """Append parser details beside the agent model-I/O events."""

    path = os.environ.get("OSWORLD_MODEL_IO_LOG", "").strip()
    if not path:
        return
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(event), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        LOG.exception("Failed to append OSWorld parser log to %s", path)


INSTRUCTION_TEMPLATE = (
    "# Task Instruction:\n{instruction}\n\n"
    "Please generate the next move according to the screenshot, task instruction "
    "and previous steps (if provided).\n"
)
PARSE_RETRY_TEMPLATE = """Your previous response could not be executed because its Code section was invalid:
{error}

Return a corrected response for the same screenshot and task. Keep the required
## Action / ## Code format, emit syntactically valid Python, and do not repeat
the invalid code. Do not claim success merely because parsing failed."""
PRE_DONE_CHECKLIST = """Before returning computer.terminate with status=success, re-read the exact task instruction and verify the current state:
- the exact target app, page, slide, sheet, column, file, and setting scope are correct;
- every negative constraint (for example, "do not" or "without") is satisfied;
- any requested output file visibly exists and is non-empty.
If any item is not verified, take one corrective or verification action instead of terminating."""
STEP_TEMPLATE = "# Step {step_num}:\n"
TEXT_HISTORY_TEMPLATE = "## Thought:\n{thought}\n\n## Action:\n{action}\n"
TEXT_HISTORY_CODE_TEMPLATE = "\n## Code:\n```python\n{code}\n```\n"
# normalized: Thought + Action everywhere (benchmark contract).
# raw_live: served output inside the live window; compacted turns normalized.
# raw_full: raw_live, plus the policy's original Code in compacted turns.
_ASSISTANT_HISTORY_REPLAY_MODES = frozenset({"normalized", "raw_live", "raw_full"})
_RAW_ASSISTANT_HISTORY_REPLAY_MODES = frozenset({"raw_live", "raw_full"})
# osworld: text-folded history from ``history_policy`` (reference agent).
# cc_chat: chat-style history. Every turn stays a chat turn; dropped screenshots become a marker at the start of each omitted
# run; the first screenshot is never dropped; and the image window is a frozen
# base of the last ``cc_keep_last_groups`` observations plus a growing tail,
# re-based once it holds more than ``cc_max_active_images`` images.
_HISTORY_LAYOUTS = frozenset({"osworld", "cc_chat"})
CC_OMITTED_IMAGE_MARKER = "[Earlier image omitted]"
ASSISTANT_HISTORY_TEMPLATE_THINKING = "<think>\n{thought}\n</think>\n## Action:\n{action}\n"
ASSISTANT_HISTORY_TEMPLATE_NON_THINKING = "## Thought:\n{thought}\n\n## Action:\n{action}\n"

# Keep the validated checkpoint prompt spelling stable. Although "passoword"
# is misspelled, changing prompt bytes here would make maintained runs differ
# from the best-known Nano Omni OSWorld recipe.
SYSTEM_PROMPT_THINKING = """
You are a GUI agent. You are given an instruction, a screenshot of the screen and your previous interactions with the computer. You need to perform a series of actions to complete the task. The passoword of the computer is {password}.

For each step, provide your response in this format:
{thought}
## Action:
{action}
## Code:
{code}

In the code section, the code should be either pyautogui code or one of the following functions wrapped in the code block:
- {"name": "computer.wait", "description": "Make the computer wait for 20 seconds for installation, running code, etc.", "parameters": {"type": "object", "properties": {}, "required": []}}
- {"name": "computer.terminate", "description": "Terminate the current task and report its completion status", "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["success", "failure"], "description": "The status of the task"}, "answer": {"type": "string", "description": "The answer of the task"}}, "required": ["status"]}}
""".strip()

SYSTEM_PROMPT_NON_THINKING = """
You are a GUI agent. You are given an instruction, a screenshot of the screen and your previous interactions with the computer. You need to perform a series of actions to complete the task. The passoword of the computer is {password}.

For each step, provide your response in this format:
## Thought
{thought}
## Action:
{action}
## Code:
{code}

In the code section, the code should be either pyautogui code or one of the following functions wrapped in the code block:
- {"name": "computer.wait", "description": "Make the computer wait for 20 seconds for installation, running code, etc.", "parameters": {"type": "object", "properties": {}, "required": []}}
- {"name": "computer.terminate", "description": "Terminate the current task and report its completion status", "parameters": {"type": "object", "properties": {"status": {"type": "string", "enum": ["success", "failure"], "description": "The status of the task"}, "answer": {"type": "string", "description": "The answer of the task"}}, "required": ["status"]}}
""".strip()

_CODE_BLOCK_RE = re.compile(r"```(?:code|python|py|json)?[ \t]*\r?\n?(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think(?:ing)?>\s*(.*?)\s*</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_PYAUTOGUI_CALL_RE = re.compile(
    r"pyautogui\.(click|rightClick|middleClick|doubleClick|tripleClick|moveTo|dragTo)\(([^()\n]*)\)"
)
_XY_POSITIONAL_METHODS = {
    "click",
    "rightClick",
    "middleClick",
    "doubleClick",
    "tripleClick",
    "moveTo",
    "dragTo",
}


def _encode_image(image_content: bytes) -> str:
    return base64.b64encode(image_content).decode("utf-8")


# A rejected request and a malformed sample are different defects with
# different remedies, and the old code funnelled both into one bucket named
# after only one of them.  Classify explicitly so telemetry can tell a server
# 4xx apart from the model emitting a stop token mid-string.
_CONTEXT_OVERFLOW_MARKERS = (
    "maximum context length",
    "context_length_exceeded",
    "exceeds model",
    "reduce the length",
    "input length",
    "prompt is too long",
    "please reduce",
)

# One bucket named "model_response_invalid" made a server 4xx and a
# malformed sample indistinguishable in telemetry. Keep the family name for
# consumers that aggregate, but report the specific defect.
MODEL_FAILURE_OUTCOMES = {
    "context_overflow": "model_context_overflow",
    "transport_error": "model_call_failed",
    "output_truncated": "model_output_truncated",
    "empty_response": "model_response_empty",
    "unparseable": "model_response_unparseable",
}

MODEL_FAILURE_KINDS = (
    "context_overflow",
    "transport_error",
    "output_truncated",
    "empty_response",
    "unparseable",
)


def _failure_status_code(exc: BaseException) -> int | None:
    for holder in (exc, getattr(exc, "response", None)):
        code = getattr(holder, "status_code", None)
        if isinstance(code, int):
            return code
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def classify_model_failure(exc: BaseException, *, model_call_completed: bool) -> str:
    """Name the defect behind one failed sampling attempt.

    ``context_overflow`` is the only kind a retry cannot fix on its own: the
    request is deterministically rejected, so resending it unchanged burns the
    whole retry budget. Callers are expected to shrink the prompt instead.
    """

    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in _CONTEXT_OVERFLOW_MARKERS):
        return "context_overflow"
    if not model_call_completed:
        return "transport_error"
    if "finish_reason=" in text and "length" in text:
        # The finish-reason guard runs before the parser, so this is the only
        # kind that really means "the sampler hit its token budget".
        return "output_truncated"
    if "has no content" in text:
        return "empty_response"
    return "unparseable"


def _response_parts(response: Any) -> tuple[str, str]:
    """Return ``(content, reasoning)`` for OpenAI-style strings or messages."""

    if isinstance(response, str):
        match = _THINK_RE.search(response)
        return response, match.group(1).strip() if match else ""
    if isinstance(response, Mapping):
        content = response.get("content") or ""
        reasoning = response.get("reasoning_content") or response.get("reasoning") or ""
        return str(content), str(reasoning)

    content = getattr(response, "content", "") or ""
    reasoning = getattr(response, "reasoning_content", "") or getattr(response, "reasoning", "") or ""
    return str(content), str(reasoning)


def normalize_response_content(content: str) -> str:
    """Normalize serialized newlines outside fenced code blocks.

    The public BF16 checkpoint can emit literal ``\\n`` around Action/Code
    headings. Preserve escapes inside Python fences while restoring the prose
    structure expected by the Nemotron response parser.
    """

    if not isinstance(content, str):
        return ""
    segments = content.split("```")
    for index in range(0, len(segments), 2):
        segments[index] = segments[index].replace("\\r\\n", "\n").replace("\\n", "\n")
    return "```".join(segments)


def normalize_python_code_newlines(code: str) -> str:
    """Restore structural ``\\n`` escapes while preserving string literals.

    The model occasionally emits a fenced action such as
    ``\\npyautogui.click(...)\\n``.  Decoding every escape would corrupt valid
    payloads like ``pyautogui.write('first\\nsecond')``.  This small lexical
    scanner restores newline escapes only outside Python string literals.
    Syntax validation later in the pipeline remains the final safety check.
    """

    if not isinstance(code, str) or "\\n" not in code:
        return code

    output: List[str] = []
    quote = ""
    in_comment = False
    index = 0
    while index < len(code):
        if quote:
            if code.startswith(quote, index):
                output.append(quote)
                index += len(quote)
                quote = ""
            elif code[index] == "\\" and index + 1 < len(code):
                output.append(code[index : index + 2])
                index += 2
            else:
                output.append(code[index])
                index += 1
            continue

        if code.startswith("\\r\\n", index):
            output.append("\n")
            index += 4
            in_comment = False
            continue
        if code.startswith("\\n", index):
            output.append("\n")
            index += 2
            in_comment = False
            continue
        if code[index] == "\n":
            output.append("\n")
            index += 1
            in_comment = False
            continue
        if in_comment:
            output.append(code[index])
            index += 1
            continue
        if code[index] == "#":
            in_comment = True
            output.append(code[index])
            index += 1
            continue
        if code.startswith("'''", index) or code.startswith('"""', index):
            quote = code[index : index + 3]
            output.append(quote)
            index += 3
            continue
        if code[index] in {"'", '"'}:
            quote = code[index]
        output.append(code[index])
        index += 1
    return "".join(output)


# Model output dialects can differ even when prompts request the same schema.
# When onboarding or upgrading a model, capture its lossless raw response and
# add a regression case for each newly observed, unambiguous section layout
# before widening this parser. Keep ``## Code`` as the explicit execution
# boundary: compatibility must never fall back to extracting code from
# arbitrary prose or unrelated Markdown fences.


def _extract_markdown_section(content: str, name: str) -> str | None:
    """Return an explicit ``## <name>`` section in common model formats.

    Both of these unambiguous forms are accepted::

        ## Action:\nClick the target.
        ## Action: Click the target.

    The section remains bounded by the next level-two Markdown heading. Plain
    prose labels such as ``Action:`` are deliberately not accepted, so parser
    flexibility does not turn arbitrary response text into executable input.
    """

    match = re.search(
        rf"^[ \t]*##[ \t]+{re.escape(name)}[ \t]*:?[ \t]*(?:\r?\n)?(.*?)(?=^[ \t]*##(?:[ \t]+|$)|\Z)",
        content,
        re.DOTALL | re.MULTILINE | re.IGNORECASE,
    )
    return match.group(1).strip() if match else None


def _literal_number(node: ast.AST) -> float | None:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _project_xy(
    x: float,
    y: float,
    *,
    screen_width: int,
    screen_height: int,
    coordinate_type: str,
) -> tuple[int, int]:
    if coordinate_type == "absolute":
        return round(x), round(y)
    if coordinate_type == "qwen25":
        return round(x / 1000 * screen_width), round(y / 1000 * screen_height)
    if abs(x) <= 1.0 and abs(y) <= 1.0:
        return round(x * screen_width), round(y * screen_height)
    return round(x), round(y)


def project_pyautogui_coordinates(
    code: str,
    *,
    screen_width: int,
    screen_height: int,
    coordinate_type: str = "relative",
) -> str:
    """Project literal x/y pairs in common pyautogui calls to screen pixels."""

    if coordinate_type not in {"relative", "absolute", "qwen25"}:
        raise ValueError(f"Unsupported coordinate_type: {coordinate_type}")

    def replace(match: re.Match[str]) -> str:
        method, arguments = match.groups()
        try:
            parsed = ast.parse(f"f({arguments})", mode="eval").body
        except SyntaxError:
            return match.group(0)
        if not isinstance(parsed, ast.Call) or method not in _XY_POSITIONAL_METHODS:
            return match.group(0)

        x_node = parsed.args[0] if len(parsed.args) > 0 else None
        y_node = parsed.args[1] if len(parsed.args) > 1 else None
        x_keyword = next((kw for kw in parsed.keywords if kw.arg == "x"), None)
        y_keyword = next((kw for kw in parsed.keywords if kw.arg == "y"), None)
        x_node = x_node or (x_keyword.value if x_keyword else None)
        y_node = y_node or (y_keyword.value if y_keyword else None)
        if x_node is None or y_node is None:
            return match.group(0)

        x_value = _literal_number(x_node)
        y_value = _literal_number(y_node)
        if x_value is None or y_value is None:
            return match.group(0)
        projected_x, projected_y = _project_xy(
            x_value,
            y_value,
            screen_width=screen_width,
            screen_height=screen_height,
            coordinate_type=coordinate_type,
        )

        if len(parsed.args) > 0:
            parsed.args[0] = ast.Constant(projected_x)
        elif x_keyword is not None:
            x_keyword.value = ast.Constant(projected_x)
        if len(parsed.args) > 1:
            parsed.args[1] = ast.Constant(projected_y)
        elif y_keyword is not None:
            y_keyword.value = ast.Constant(projected_y)

        rendered = [ast.unparse(arg) for arg in parsed.args]
        rendered.extend(f"{kw.arg}={ast.unparse(kw.value)}" for kw in parsed.keywords if kw.arg)
        return f"pyautogui.{method}({', '.join(rendered)})"

    return _PYAUTOGUI_CALL_RE.sub(replace, code)


def parse_nemotron_response(
    response: Any,
    *,
    screen_size: tuple[int, int],
    coordinate_type: str,
    thinking: bool,
) -> tuple[str, List[str], Dict[str, Any]]:
    """Parse the Nemotron GUI protocol into OSWorld actions."""

    content, reasoning = _response_parts(response)
    content = normalize_response_content(content).lstrip()
    sections: Dict[str, Any] = {"thought": reasoning if thinking else ""}
    if not thinking:
        thought = _extract_markdown_section(content, "Thought")
        if thought is not None:
            sections["thought"] = thought

    action = _extract_markdown_section(content, "Action") or ""
    sections["action"] = action

    # Code is the execution authority. Require an explicit Code section, but
    # accept its payload on the heading line, the following line, or in a
    # supported Markdown fence. Never execute an unrelated global code block.
    code_section = _extract_markdown_section(content, "Code")
    if code_section is None:
        error = "<Error>: no explicit ## Code section found"
        return error, [], sections
    code_blocks = _CODE_BLOCK_RE.findall(code_section)
    if code_blocks:
        raw_code = code_blocks[-1].strip()
    else:
        if code_section.startswith("```"):
            error = "<Error>: unsupported or unterminated Code fence"
            return error, [], sections
        raw_code = code_section
    original_code = normalize_python_code_newlines(raw_code).strip()
    if not original_code:
        error = "<Error>: the ## Code section is empty"
        return error, [], sections
    if original_code != raw_code:
        sections["raw_code"] = raw_code
    sections["original_code"] = original_code
    lowered = original_code.lower()
    if "computer.wait" in lowered:
        sections["code"] = "WAIT"
        return action or "Wait for the computer.", ["WAIT"], sections
    if "computer.terminate" in lowered:
        status_match = re.search(
            r"[\"']?status[\"']?\s*[:=]\s*[\"'](success|failure)[\"']",
            original_code,
            re.IGNORECASE,
        )
        if not status_match:
            error = "<Error>: computer.terminate is missing a success/failure status"
            return error, [], sections
        terminal = "DONE" if status_match.group(1).lower() == "success" else "FAIL"
        sections["code"] = terminal
        return action or original_code, [terminal], sections

    projected = project_pyautogui_coordinates(
        original_code,
        screen_width=screen_size[0],
        screen_height=screen_size[1],
        coordinate_type=coordinate_type,
    )
    sections["code"] = projected
    if not projected:
        error = "<Error>: the ## Code section is empty"
        return error, [], sections
    # Action and Thought are descriptive metadata; a missing description must
    # not discard an explicit, validated Code section. Keep the inference
    # visible in parser logs and textual history.
    if not action:
        action = "Execute the provided code."
        sections["action"] = action
        sections["action_inferred"] = True
    return action, [projected], sections


def _validate_python_actions(actions: List[str]) -> None:
    """Reject malformed Python before OSWorld silently discards its return code."""

    for action in actions:
        if action in {"DONE", "FAIL", "WAIT"}:
            continue
        try:
            compile(action, "<osworld-action>", "exec")
        except SyntaxError as exc:
            raise ValueError(f"Invalid Python action: {exc.msg} (line {exc.lineno}, offset {exc.offset})") from exc


DEFAULT_NEMOTRON_PROTOCOL_ID = "nano-omni-v3-osworld-v1"
NEMOTRON_AGENT_OPTION_DEFAULTS: Dict[str, Any] = {
    "coordinate_type": "relative",
    "thinking": True,
    "parse_retries": 5,
    "parse_error_feedback": False,
    "parse_retry_temperature": None,
    "pre_done_checklist": False,
    "repeated_action_warning_threshold": 0,
    "repeated_action_window": 12,
}
# shrink: drop one live image per overflow and retry the step.
# stop: end the rollout at the first overflow and score it as is.
_CONTEXT_OVERFLOW_POLICIES = frozenset({"shrink", "stop"})
# evaluate: an episode the policy never terminated is scored on its final state.
# fail: like the reference Nemotron agent, reaching the step horizon, exhausting
# parse retries or the context-limit stop executes FAIL, so OSWorld scores a
# feasible task 0 unless the policy itself returned computer.terminate.
_UNTERMINATED_EPISODE_POLICIES = frozenset({"evaluate", "fail", "mask"})


def normalize_nemotron_agent_options(options: Mapping[str, Any]) -> Dict[str, Any]:
    """Apply the constructor's behavioral defaults and normalizations once."""

    normalized = dict(NEMOTRON_AGENT_OPTION_DEFAULTS)
    normalized.update({field: options[field] for field in normalized if field in options})
    coordinate_type = normalized["coordinate_type"]
    if coordinate_type not in {"relative", "absolute", "qwen25"}:
        raise ValueError(f"Unsupported coordinate_type: {coordinate_type}")
    assistant_history_replay = options.get("assistant_history_replay", "normalized")
    if assistant_history_replay not in _ASSISTANT_HISTORY_REPLAY_MODES:
        raise ValueError("assistant_history_replay must be 'normalized', 'raw_live' or 'raw_full'")
    retry_temperature = normalized["parse_retry_temperature"]
    result = {
        "coordinate_type": coordinate_type,
        "thinking": bool(normalized["thinking"]),
        "parse_retries": max(1, int(normalized["parse_retries"])),
        "parse_error_feedback": bool(normalized["parse_error_feedback"]),
        "parse_retry_temperature": (None if retry_temperature is None else max(0.0, float(retry_temperature))),
        "pre_done_checklist": bool(normalized["pre_done_checklist"]),
        "repeated_action_warning_threshold": max(0, int(normalized["repeated_action_warning_threshold"])),
        "repeated_action_window": max(1, int(normalized["repeated_action_window"])),
    }
    # Keep the published normalized benchmark contract byte-identical while
    # assigning raw replay its own explicit semantic identity.
    if assistant_history_replay != "normalized":
        result["assistant_history_replay"] = assistant_history_replay
    context_overflow_policy = options.get("context_overflow_policy", "shrink")
    if context_overflow_policy not in _CONTEXT_OVERFLOW_POLICIES:
        raise ValueError("context_overflow_policy must be 'shrink' or 'stop'")
    if context_overflow_policy != "shrink":
        result["context_overflow_policy"] = context_overflow_policy
    prompt_token_limit = options.get("context_prompt_token_limit")
    if prompt_token_limit is not None:
        if type(prompt_token_limit) is not int or prompt_token_limit <= 0:
            raise ValueError("context_prompt_token_limit must be a positive integer")
        result["context_prompt_token_limit"] = prompt_token_limit
    unterminated_episode_policy = options.get("unterminated_episode_policy", "evaluate")
    if unterminated_episode_policy not in _UNTERMINATED_EPISODE_POLICIES:
        raise ValueError("unterminated_episode_policy must be 'evaluate', 'fail', or 'mask'")
    if unterminated_episode_policy != "evaluate":
        result["unterminated_episode_policy"] = unterminated_episode_policy
    history_layout = options.get("history_layout", "osworld")
    if history_layout not in _HISTORY_LAYOUTS:
        raise ValueError("history_layout must be 'osworld' or 'cc_chat'")
    if history_layout == "cc_chat":
        if assistant_history_replay != "raw_full":
            raise ValueError("history_layout='cc_chat' replays served outputs and requires raw_full")
        if context_overflow_policy != "stop":
            # Shrinking replans through history_policy, which cc_chat does not use.
            raise ValueError("history_layout='cc_chat' requires context_overflow_policy='stop'")
        result["history_layout"] = history_layout
        for field, default, minimum in (
            ("cc_keep_last_groups", 2, 1),
            ("cc_max_active_images", 10, 1),
            ("cc_actions_per_chunk", 100, 1),
        ):
            value = options.get(field)
            value = default if value is None else value
            if type(value) is not int or value < minimum:
                raise ValueError(f"{field} must be an integer >= {minimum}")
            result[field] = value
        result["cc_chunk_turns_as_generated"] = bool(options.get("cc_chunk_turns_as_generated") or False)
        if result["cc_keep_last_groups"] + 1 > result["cc_max_active_images"]:
            raise ValueError("cc_max_active_images must hold the initial image plus cc_keep_last_groups")
        prompt_token_guard = options.get("cc_prompt_token_guard")
        if prompt_token_guard is not None:
            if type(prompt_token_guard) is not int or prompt_token_guard <= 0:
                raise ValueError("cc_prompt_token_guard must be a positive integer")
            result["cc_prompt_token_guard"] = prompt_token_guard
    # Opt-in response-handling switches. Only non-default values
    # enter the contract, so existing contracts stay byte-identical.
    for field, default in (
        ("validate_python_syntax", True),
        ("require_clean_finish", True),
        ("train_invalid_terminal_call", False),
        ("legacy_response_parser", False),
        ("mask_context_limit", False),
    ):
        value = options.get(field)
        value = default if value is None else value
        if type(value) is not bool:
            raise ValueError(f"{field} must be a boolean")
        if value != default:
            result[field] = value
    if result.get("train_invalid_terminal_call") and unterminated_episode_policy != "fail":
        # Only the fail policy turns an invalid response into a scored episode end.
        raise ValueError("train_invalid_terminal_call requires unterminated_episode_policy='fail'")
    if result.get("mask_context_limit") and options.get("context_overflow_policy") != "stop":
        raise ValueError("mask_context_limit requires context_overflow_policy='stop'")
    if options.get("canonical_harness") is not None:
        from responses_api_agents.osworld_agent.canonical_agent import normalize_canonical_harness  # noqa: PLC0415

        result["canonical_harness"] = normalize_canonical_harness(options["canonical_harness"])
    return result


# Preserve the existing public name for callers which define Markdown protocols.
NemotronModelProtocol = OSWorldModelProtocol


MODEL_PROTOCOL_REGISTRY: Dict[str, OSWorldModelProtocol] = {
    DEFAULT_NEMOTRON_PROTOCOL_ID: NemotronModelProtocol(
        protocol_id=DEFAULT_NEMOTRON_PROTOCOL_ID,
        parser_id="nemotron-v3-nano-omni-parser-v1",
        instruction_template=INSTRUCTION_TEMPLATE,
        step_template=STEP_TEMPLATE,
        text_history_template=TEXT_HISTORY_TEMPLATE,
        system_prompt_thinking=SYSTEM_PROMPT_THINKING,
        system_prompt_non_thinking=SYSTEM_PROMPT_NON_THINKING,
        assistant_history_template_thinking=ASSISTANT_HISTORY_TEMPLATE_THINKING,
        assistant_history_template_non_thinking=ASSISTANT_HISTORY_TEMPLATE_NON_THINKING,
        parser=parse_nemotron_response,
    ),
    SUPER35_PROTOCOL_ID: SUPER35_PROTOCOL,
}


NEMOTRON_PROTOCOL_REGISTRY = MODEL_PROTOCOL_REGISTRY


def resolve_model_protocol(protocol_id: str | None = None) -> OSWorldModelProtocol:
    """Resolve a named model protocol and fail closed on unknown identities."""

    resolved_id = protocol_id or DEFAULT_NEMOTRON_PROTOCOL_ID
    try:
        return MODEL_PROTOCOL_REGISTRY[resolved_id]
    except KeyError as exc:
        allowed = ", ".join(sorted(MODEL_PROTOCOL_REGISTRY))
        raise ValueError(f"Unknown model_protocol_id={resolved_id!r}. Allowed: {allowed}") from exc


def resolve_nemotron_protocol(protocol_id: str | None = None) -> OSWorldModelProtocol:
    """Compatibility name for the model protocol registry."""

    return resolve_model_protocol(protocol_id)


class OSWorldProtocolAgent:
    """Shared screenshot agent loop with a registered model-facing protocol."""

    def __init__(
        self,
        model: str,
        max_steps: int,
        max_image_history_length: int | None = None,
        max_live_images: int | None = None,
        history_policy: Mapping[str, Any] | HistoryPolicySpec | None = None,
        model_protocol_id: str | None = None,
        assistant_history_replay: str = "normalized",
        context_overflow_policy: str = "shrink",
        context_prompt_token_limit: int | None = None,
        unterminated_episode_policy: str = "evaluate",
        history_layout: str = "osworld",
        cc_keep_last_groups: int | None = None,
        cc_max_active_images: int | None = None,
        cc_actions_per_chunk: int | None = None,
        cc_chunk_turns_as_generated: bool = False,
        cc_prompt_token_guard: int | None = None,
        validate_python_syntax: bool = True,
        require_clean_finish: bool = True,
        train_invalid_terminal_call: bool = False,
        legacy_response_parser: bool = False,
        mask_context_limit: bool = False,
        platform: str = "ubuntu",
        max_tokens: int = 16384,
        top_p: float | None = 0.95,
        temperature: float = 1.0,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        screen_size: Tuple[int, int] = (1920, 1080),
        coordinate_type: str = "relative",
        client_password: str = "password",  # pragma: allowlist secret
        thinking: bool = True,
        parse_retries: int = 5,
        parse_error_feedback: bool = False,
        parse_retry_temperature: float | None = None,
        pre_done_checklist: bool = False,
        repeated_action_warning_threshold: int = 0,
        repeated_action_window: int = 12,
        log_context: Mapping[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        behavior_options = normalize_nemotron_agent_options(
            {
                "coordinate_type": coordinate_type,
                "thinking": thinking,
                "parse_retries": parse_retries,
                "parse_error_feedback": parse_error_feedback,
                "parse_retry_temperature": parse_retry_temperature,
                "pre_done_checklist": pre_done_checklist,
                "repeated_action_warning_threshold": repeated_action_warning_threshold,
                "repeated_action_window": repeated_action_window,
                "assistant_history_replay": assistant_history_replay,
                "context_overflow_policy": context_overflow_policy,
                "context_prompt_token_limit": context_prompt_token_limit,
                "unterminated_episode_policy": unterminated_episode_policy,
                "history_layout": history_layout,
                "cc_keep_last_groups": cc_keep_last_groups,
                "cc_max_active_images": cc_max_active_images,
                "cc_actions_per_chunk": cc_actions_per_chunk,
                "cc_chunk_turns_as_generated": cc_chunk_turns_as_generated,
                "cc_prompt_token_guard": cc_prompt_token_guard,
                "validate_python_syntax": validate_python_syntax,
                "require_clean_finish": require_clean_finish,
                "train_invalid_terminal_call": train_invalid_terminal_call,
                "legacy_response_parser": legacy_response_parser,
                "mask_context_limit": mask_context_limit,
            }
        )
        if action_space != "pyautogui":
            raise ValueError("OSWorldProtocolAgent only supports pyautogui")
        if observation_type != "screenshot":
            raise ValueError("OSWorldProtocolAgent only supports screenshot observations")

        self.model = model
        self.platform = platform
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.coordinate_type = behavior_options["coordinate_type"]
        self.screen_size = screen_size
        if history_policy is not None:
            if max_image_history_length is not None or max_live_images is not None:
                raise ValueError(
                    "history_policy cannot be combined with legacy max_image_history_length/max_live_images"
                )
            self.history_policy = (
                history_policy
                if isinstance(history_policy, HistoryPolicySpec)
                else HistoryPolicySpec.from_mapping(history_policy)
            )
        else:
            self.history_policy = HistoryPolicySpec.from_legacy(
                keep_images=3 if max_image_history_length is None else max_image_history_length,
                max_live_images=max_live_images,
            )
        # Compatibility aliases remain observable for callers which inspected
        # these attributes, but the policy object is now the authority.
        self.max_image_history_length = self.history_policy.low_water
        self.max_live_images = self.history_policy.high_water
        self.model_protocol = resolve_model_protocol(model_protocol_id)
        self.model_protocol.check_coordinate_type(self.coordinate_type)
        self.model_protocol_id = self.model_protocol.protocol_id
        self.assistant_history_replay = behavior_options.get("assistant_history_replay", "normalized")
        self.context_overflow_policy = behavior_options.get("context_overflow_policy", "shrink")
        self.context_prompt_token_limit = behavior_options.get("context_prompt_token_limit")
        self.unterminated_episode_policy = behavior_options.get("unterminated_episode_policy", "evaluate")
        self.history_layout = behavior_options.get("history_layout", "osworld")
        self.cc_keep_last_groups = behavior_options.get("cc_keep_last_groups")
        self.cc_max_active_images = behavior_options.get("cc_max_active_images")
        self.cc_actions_per_chunk = behavior_options.get("cc_actions_per_chunk")
        self.cc_chunk_turns_as_generated = behavior_options.get("cc_chunk_turns_as_generated", False)
        self.cc_prompt_token_guard = behavior_options.get("cc_prompt_token_guard")
        self.validate_python_syntax = behavior_options.get("validate_python_syntax", True)
        self.require_clean_finish = behavior_options.get("require_clean_finish", True)
        self.train_invalid_terminal_call = behavior_options.get("train_invalid_terminal_call", False)
        self.legacy_response_parser = behavior_options.get("legacy_response_parser", False)
        self.mask_context_limit = behavior_options.get("mask_context_limit", False)
        self.max_steps = max_steps
        self.client_password = client_password
        self.thinking = behavior_options["thinking"]
        self.parse_retries = behavior_options["parse_retries"]
        removed_options = sorted(option for option in ("training_mode", "training_turn_strategy") if option in _kwargs)
        if removed_options:
            raise ValueError(
                "OSWorld no longer accepts training-specific agent switches: " + ", ".join(removed_options)
            )
        self.parse_error_feedback = behavior_options["parse_error_feedback"]
        self.parse_retry_temperature = behavior_options["parse_retry_temperature"]
        self.pre_done_checklist = behavior_options["pre_done_checklist"]
        self.repeated_action_warning_threshold = behavior_options["repeated_action_warning_threshold"]
        self.repeated_action_window = behavior_options["repeated_action_window"]
        self.behavior_options = behavior_options
        self.log_context = {
            str(key): value for key, value in dict(log_context or {}).items() if value is not None and value != ""
        }
        self.system_prompt = self.model_protocol.system_prompt(
            thinking=self.thinking,
            password=client_password,
        )
        self.assistant_history_template = self.model_protocol.assistant_history_template(thinking=self.thinking)
        self.reset()

    def reset(self, _logger: logging.Logger | None = None, **_kwargs: Any) -> None:
        self.logger = _logger or LOG
        self.observations: List[Dict[str, Any]] = []
        self.actions: List[str] = []
        self.cots: List[Dict[str, Any]] = []
        self.history_policy_state = HistoryPolicyState()
        self.cc_chunk_start: int | None = None
        # (turn, prompt_tokens, completion_tokens, opened_chunk) of the last
        # served call, and the measured prompt growth of one appended turn.
        self.cc_last_usage: tuple[int, int, int, bool] | None = None
        self.cc_turn_growth: int | None = None
        self.cc_first_prompt_tokens: int | None = None
        self.cc_guard_rebases = 0
        # Turns folded into the text summary. Replaces the former
        # ``compacted_before`` scalar, which assumed the live images were one
        # contiguous suffix and is meaningless once a policy keeps a sink.
        self.compacted_turns: tuple[int, ...] = ()
        self.snapshot_window: Dict[str, Any] = {
            "prompt_snapshot_count": 0,
            "snapshot_window_start": 0,
            "snapshot_image_intervals": [],
            "snapshot_sink_size": self.history_policy.sink,
            "snapshot_image_budget_clamped": False,
            "snapshot_compaction_triggered": False,
            "snapshot_window_min": self.max_image_history_length,
            "snapshot_window_max": self.max_live_images,
            "history_policy_id": self.history_policy.policy_id,
            "history_policy_name": self.history_policy.name,
            "history_policy_schema_version": self.history_policy.schema_version,
            "history_policy_compaction_epoch": 0,
        }

    @property
    def agent_contract(self) -> Dict[str, Any]:
        """Observed model/history contract used by this agent instance."""

        return {
            "schema_version": 1,
            "model_protocol": self.model_protocol.to_contract(thinking=self.thinking),
            "history_policy": self.history_policy.to_contract(),
            "agent_options": dict(self.behavior_options),
        }

    def call_llm(self, payload: Dict[str, Any], _model: str | None = None) -> Any:
        """Injected by ``client.run_osworld_task`` before the first prediction."""

        raise RuntimeError("OSWorldProtocolAgent requires an injected Gym model transport")

    def _log_event_context(self, *, step: int, parse_attempt: int) -> Dict[str, Any]:
        context = dict(self.log_context)
        context.update({"step": step, "parse_attempt": parse_attempt})
        return context

    def _assistant_history(self, cot: Dict[str, Any]) -> str:
        if self.assistant_history_replay in _RAW_ASSISTANT_HISTORY_REPLAY_MODES:
            raw_output = cot.get("raw_output")
            if not isinstance(raw_output, str) or not raw_output:
                raise ValueError(f"{self.assistant_history_replay} history is missing the served assistant output")
            return raw_output
        return self.assistant_history_template.format_map({"thought": "", "action": "", **cot})

    def _text_history(self, cot: Dict[str, Any]) -> str:
        text = self.model_protocol.text_history_template.format(
            thought=cot.get("thought", ""),
            action=cot.get("action", ""),
        )
        if self.assistant_history_replay != "raw_full":
            return text
        # Replay the policy's own coordinates, not the screen-projected
        # execution code, so compacted history matches what the model wrote.
        code = cot.get("original_code")
        if isinstance(code, str) and code:
            text += TEXT_HISTORY_CODE_TEMPLATE.format(code=code)
        return text

    @staticmethod
    def _served_assistant_output(response: Any) -> str:
        """Return the assistant bytes to replay in the next live turn.

        Gym's model boundary supplies ``raw_content`` with interleaved
        reasoning preserved. Unit/standalone callers may provide the ordinary
        OpenAI content and reasoning fields instead, so reconstruct that
        representation only as a compatibility fallback.
        """

        if isinstance(response, Mapping):
            raw_content = response.get("raw_content")
            if isinstance(raw_content, str) and raw_content:
                return raw_content
        content, reasoning = _response_parts(response)
        if reasoning and _THINK_RE.search(content) is None:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return content

    def _legacy_parse(self, response: Any) -> tuple[str, List[str], Dict[str, Any]]:
        """Parse with the legacy OSWorld parser from the engine's reasoning split."""

        raw_content = response.get("raw_content") if isinstance(response, Mapping) else None
        if isinstance(raw_content, str) and raw_content.startswith("<think>") and "</think>" in raw_content:
            reasoning, _, content = raw_content[len("<think>") :].partition("</think>")
        else:
            content, reasoning = _response_parts(response)
        parser_input = normalize_vendor_parser_input({"content": content, "reasoning_content": reasoning})
        return parse_response_to_cot_and_action(
            parser_input,
            self.screen_size,
            self.coordinate_type,
            thinking=self.thinking,
        )

    def _check_prompt_token_limit(self, response: Any) -> None:
        """Reject a served call whose prompt left less than the output reserve.

        The server clamps the output budget to what remains of its window, so
        a prompt near the window still samples, usually into a truncated reply.
        """

        limit = self.context_prompt_token_limit
        if limit is None or not isinstance(response, Mapping):
            return
        prompt_tokens = response.get("prompt_tokens")
        if type(prompt_tokens) is int and prompt_tokens > limit:
            raise ValueError(
                f"context_length_exceeded: prompt_tokens={prompt_tokens} exceeds context_prompt_token_limit={limit}"
            )

    def _parse_retry_messages(
        self,
        messages: List[Dict[str, Any]],
        response: Any,
        error: str,
    ) -> List[Dict[str, Any]]:
        """Add bounded parser feedback without duplicating the screenshot."""

        content, _reasoning = _response_parts(response)
        invalid_response = content[-8000:] if content else "<empty model response>"
        return [
            *messages,
            {"role": "assistant", "content": invalid_response},
            {
                "role": "user",
                "content": (self.model_protocol.parse_retry_template or PARSE_RETRY_TEMPLATE).format(
                    error=error[-2000:]
                ),
            },
        ]

    @staticmethod
    def _is_trivial_repeat(code: str) -> bool:
        compact = re.sub(r"\s+", "", code).lower()
        return compact in {
            "wait",
            "pyautogui.sleep(0.5)",
            "pyautogui.keydown('return')pyautogui.keyup('return')",
            'pyautogui.keydown("return")pyautogui.keyup("return")',
        }

    def _repeated_action_guidance(self) -> str:
        """Warn after a non-trivial executable action repeats in a short window."""

        threshold = self.repeated_action_warning_threshold
        if threshold <= 1 or not self.cots:
            return ""
        recent = self.cots[-self.repeated_action_window :]
        signatures = [str(cot.get("code", "") or "").strip() for cot in recent]
        current = signatures[-1]
        if not current or current in {"DONE", "FAIL", "WAIT"} or self._is_trivial_repeat(current):
            return ""
        occurrences = sum(signature == current for signature in signatures)
        if occurrences < threshold:
            return ""
        return (
            "Recovery check: the same executable action appeared "
            f"{occurrences} times in the last {len(signatures)} steps. Re-read the screenshot and task. "
            "Do not repeat the same strategy unless the visible state is progressing; choose a different "
            "verifiable action or terminate with failure if the task is genuinely impossible."
        )

    def _step_guidance(self) -> str:
        guidance = []
        repeated_action = self._repeated_action_guidance()
        if repeated_action:
            guidance.append(repeated_action)
        if self.pre_done_checklist:
            guidance.append(PRE_DONE_CHECKLIST)
        return "\n\n".join(guidance)

    def _messages(
        self,
        instruction: str,
        obs: Dict[str, Any],
        *,
        max_images: int | None = None,
    ) -> List[Dict[str, Any]]:
        if self.history_layout == "cc_chat":
            return self._cc_messages(instruction, obs)
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        instruction_prompt = self.model_protocol.instruction_template.format(instruction=instruction)
        action_count = len(self.actions)
        plan = plan_history(
            self.history_policy,
            self.history_policy_state,
            completed_turns=action_count,
            max_images=max_images,
        )
        self.history_policy_state = plan.next_state
        self.compacted_turns = plan.text_turns
        self.snapshot_window = plan.telemetry()
        if self.model_protocol.message_renderer is not None:
            return self.model_protocol.message_renderer(
                ProtocolMessageContext(
                    instruction=instruction,
                    system_prompt=self.system_prompt,
                    observations=self.observations,
                    assistant_history=[self._assistant_history(cot) for cot in self.cots],
                    current_observation=obs,
                    image_turns=frozenset(plan.image_turns),
                    guidance=self._step_guidance(),
                )
            )

        # Walk the plan in turn order and flush a text block whenever a run of
        # folded turns ends.  For a single leading text run -- every policy
        # shipped before sink_window -- this reproduces the previous rendering
        # byte for byte.  It is also the only ordering that stays correct once
        # a policy keeps a sink, because there the summary of the folded middle
        # must land *after* the sink images and *before* the recent window,
        # not attached to whichever image happens to come first.
        pending_text: List[int] = []

        def _flush_text() -> str:
            if not pending_text:
                return ""
            history_parts = [
                self.model_protocol.step_template.format(step_num=index + 1) + self._text_history(self.cots[index])
                for index in pending_text
            ]
            pending_text.clear()
            return "# Previous History Actions:\n" + "\n".join(history_parts) + "\n"

        image_history = 0
        for decision in plan.decisions:
            index = decision.turn_index
            if index >= action_count:
                break
            if decision.disposition != "live_image":
                pending_text.append(index)
                continue
            image_history += 1
            user_text = instruction_prompt + _flush_text()
            user_text += f"You are currently on Step {index + 1}.\n"
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{_encode_image(self.observations[index]['screenshot'])}"
                            },
                        },
                        {"type": "text", "text": user_text},
                    ],
                }
            )
            messages.append({"role": "assistant", "content": self._assistant_history(self.cots[index])})

        current_text = instruction_prompt + _flush_text()
        current_text += f"You are currently on Step {len(self.actions) + 1}.\n"
        guidance = self._step_guidance()
        if guidance:
            current_text += f"\n{guidance}\n"
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_encode_image(obs['screenshot'])}"},
                    },
                    {"type": "text", "text": current_text},
                ],
            }
        )
        return messages

    def _cc_prompt_guard_exceeded(self, chunk_start: int, turn: int) -> bool:
        """Predict whether the next in-chunk prompt crosses the CC token guard.

        A non-empty chunk is closed before its prompt exceeds the guard. Appending one turn grows
        the prompt by the previous completion plus one observation, whose size
        is measured from consecutive in-chunk calls of this episode.
        """

        if self.cc_prompt_token_guard is None or self.cc_last_usage is None or turn <= chunk_start:
            return False
        last_turn, prompt_tokens, completion_tokens, _ = self.cc_last_usage
        if last_turn != turn - 1:
            return False
        growth = self.cc_turn_growth if self.cc_turn_growth is not None else self.cc_first_prompt_tokens
        if growth is None:
            return False
        return prompt_tokens + completion_tokens + growth > self.cc_prompt_token_guard

    def _record_cc_usage(self, response: Any) -> None:
        if not isinstance(response, Mapping):
            return
        prompt_tokens = response.get("prompt_tokens")
        completion_tokens = response.get("completion_tokens")
        if type(prompt_tokens) is not int or type(completion_tokens) is not int:
            return
        turn = len(self.actions)
        opened_chunk = bool(self.snapshot_window.get("snapshot_compaction_triggered")) or turn == 0
        if turn == 0:
            self.cc_first_prompt_tokens = prompt_tokens
        last = self.cc_last_usage
        if last is not None and last[0] == turn - 1 and not opened_chunk:
            self.cc_turn_growth = prompt_tokens - last[1] - last[2]
        self.cc_last_usage = (turn, prompt_tokens, completion_tokens, opened_chunk)

    def _cc_retained_turns(self, chunk_start: int, turn: int) -> frozenset[int]:
        keep = self.cc_keep_last_groups
        base = set(range(max(1, chunk_start - keep + 1), chunk_start + 1)) if keep else set()
        return frozenset({0, *base, *range(chunk_start + 1, turn + 1)})

    @staticmethod
    def _cc_assistant_history(raw_output: str, *, spliced: bool) -> str:
        """Render one served output as the CC prompt showed it.

        CC re-rendered history from the parser's reasoning field, which the
        template wraps as ``<think>\\n{reasoning}\\n</think>\\n{content}``.
        With token capture, calls inside a chunk instead continued from the
        parent's exact tokens. Replaying the served message unchanged is what
        lets source-history capture admit the call as the parent's
        continuation, so the engine splices those exact tokens.
        """

        if spliced or not raw_output.startswith("<think>") or "</think>" not in raw_output:
            return raw_output
        reasoning, _, content = raw_output[len("<think>") :].partition("</think>")
        if not reasoning.strip():
            return content
        return f"<think>\n{reasoning}\n</think>\n{content}"

    def _cc_messages(self, instruction: str, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        turn = len(self.actions)
        chunk_start = self.cc_chunk_start
        rebased = (
            chunk_start is None
            or turn - chunk_start >= self.cc_actions_per_chunk
            or len(self._cc_retained_turns(chunk_start, turn)) > self.cc_max_active_images
        )
        if not rebased and self._cc_prompt_guard_exceeded(chunk_start, turn):
            rebased = True
            self.cc_guard_rebases += 1
            self.logger.warning(
                "OSWORLD_CC_PROMPT_GUARD|step=%d|chunk_start=%d|last_prompt_tokens=%d|turn_growth=%s",
                turn + 1,
                chunk_start,
                self.cc_last_usage[1],
                self.cc_turn_growth,
            )
        if rebased:
            chunk_start = turn
            self.cc_chunk_start = turn
        retained = self._cc_retained_turns(chunk_start, turn)
        instruction_prompt = self.model_protocol.instruction_template.format(instruction=instruction)

        def _user(index: int, screenshot: bytes) -> Dict[str, Any]:
            parts: List[Dict[str, Any]] = []
            if index in retained:
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_encode_image(screenshot)}"},
                    }
                )
            elif index - 1 in retained:
                parts.append({"type": "text", "text": CC_OMITTED_IMAGE_MARKER})
            parts.append({"type": "text", "text": instruction_prompt + f"You are currently on Step {index + 1}.\n"})
            return {"role": "user", "content": parts}

        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        for index in range(turn):
            raw_output = self.cots[index].get("raw_output")
            if not isinstance(raw_output, str) or not raw_output:
                raise ValueError("cc_chat history is missing the served assistant output")
            messages.append(_user(index, self.observations[index]["screenshot"]))
            messages.append(
                {
                    "role": "assistant",
                    "content": self._cc_assistant_history(
                        raw_output, spliced=self.cc_chunk_turns_as_generated and index >= chunk_start
                    ),
                }
            )
        messages.append(_user(turn, obs["screenshot"]))

        self.compacted_turns = tuple(index for index in range(turn + 1) if index not in retained)
        intervals: List[List[int]] = []
        for index in sorted(retained):
            if intervals and intervals[-1][1] == index:
                intervals[-1][1] = index + 1
            else:
                intervals.append([index, index + 1])
        epoch = int(self.snapshot_window.get("history_policy_compaction_epoch") or 0)
        self.snapshot_window = {
            "prompt_snapshot_count": len(retained),
            "snapshot_window_start": chunk_start,
            "snapshot_image_intervals": intervals,
            "snapshot_sink_size": 1,
            "snapshot_image_budget_clamped": False,
            "snapshot_compaction_triggered": rebased and turn > 0,
            "snapshot_window_min": self.cc_keep_last_groups + 1,
            "snapshot_window_max": self.cc_max_active_images,
            "history_policy_id": "cc_chat",
            "history_policy_name": "cc_chat",
            "history_policy_schema_version": 1,
            "history_policy_compaction_epoch": epoch + int(rebased and turn > 0),
        }
        return messages

    def _scale_windows_scroll(self, code: str, factor: int = 50) -> str:
        if self.platform.lower() != "windows":
            return code
        pattern = re.compile(r"(pyautogui\.scroll\()\s*([-+]?\d+)\s*\)")
        return pattern.sub(lambda match: f"{match.group(1)}{int(match.group(2)) * factor})", code)

    def predict(self, instruction: str, obs: Dict[str, Any], **_kwargs: Any) -> tuple[str, List[str], Dict[str, Any]]:
        # Re-planning after a context overflow must start from the same policy
        # state as the first attempt, otherwise the window would advance once
        # per retry and the trajectory would stop being replayable.
        entry_policy_state = self.history_policy_state
        image_budget: int | None = None
        messages = self._messages(instruction, obs)
        request_messages = messages
        repeated_action_warning = bool(self._repeated_action_guidance())
        last_error = "No response"
        last_error_type = "RuntimeError"
        last_failure_stage = "model_call"
        last_failure_kind = "transport_error"
        failure_kind_counts: Dict[str, int] = {}
        prompt_shrink_events: List[Dict[str, Any]] = []
        completed_model_calls = 0
        model_calls: List[Dict[str, Any]] = []
        parsed_info: Dict[str, Any] = {"model_calls": model_calls}

        for attempt in range(self.parse_retries):
            response: Any = None
            attempt_actions: List[str] = []
            step_number = len(self.actions) + 1
            parse_attempt = attempt + 1
            call_log_context = self._log_event_context(step=step_number, parse_attempt=parse_attempt)
            call_log_context.update(
                {
                    "parse_feedback_injected": request_messages is not messages,
                    "pre_done_checklist_injected": self.pre_done_checklist,
                    "repeated_action_warning_injected": repeated_action_warning,
                    **self.snapshot_window,
                }
            )
            retry_temperature = (
                max(0.2, self.temperature) if self.parse_retry_temperature is None else self.parse_retry_temperature
            )
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": request_messages,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature if attempt == 0 else retry_temperature,
                "_nemo_gym_return_message": True,
                "_osworld_log_context": call_log_context,
            }
            if self.require_clean_finish:
                payload["_nemo_gym_require_stop"] = True
            if self.top_p is not None:
                payload["top_p"] = self.top_p
            template_kwargs = self.model_protocol.chat_template_kwargs(thinking=self.thinking)
            if template_kwargs is not None:
                payload["chat_template_kwargs"] = template_kwargs
            tools = self.model_protocol.request_tools()
            if tools is not None:
                payload["tools"] = tools
                payload["tool_choice"] = self.model_protocol.tool_choice
            if self.model_protocol.skip_special_tokens is not None:
                payload["skip_special_tokens"] = self.model_protocol.skip_special_tokens
            if self.model_protocol.preserve_response:
                payload["_nemo_gym_preserve_response"] = True
            model_call_record: Dict[str, Any] = {
                "parse_attempt": parse_attempt,
                "prompt_messages": _jsonable(request_messages),
                "response": None,
                "accepted": False,
                "parse_error": None,
                "parsed_actions": [],
                **self.snapshot_window,
            }
            model_call_completed = False
            try:
                response = self.call_llm(payload, self.model)
                model_call_completed = True
                completed_model_calls += 1
                model_call_record["response"] = _jsonable(response)
                if self.history_layout == "cc_chat":
                    self._record_cc_usage(response)
                self._check_prompt_token_limit(response)
                finish_reason = response.get("finish_reason") if isinstance(response, Mapping) else None
                if (
                    self.require_clean_finish
                    and finish_reason is not None
                    and finish_reason not in {"stop", "tool_calls"}
                ):
                    raise ValueError(f"Model response did not finish cleanly: finish_reason={finish_reason!r}")
                content, _reasoning = _response_parts(response)
                if self.legacy_response_parser:
                    low_level, actions, response_info = self._legacy_parse(response)
                    attempt_actions = list(actions)
                    parsed_info.update(response_info)
                    if is_invalid_legacy_parse(low_level, actions, response_info):
                        raise ValueError(f"<Error>: legacy parser found no executable action: {str(low_level)[:200]}")
                else:
                    tool_calls = (
                        response.get("tool_calls")
                        if isinstance(response, Mapping)
                        else getattr(response, "tool_calls", None)
                    )
                    if self.model_protocol.tool_choice == "none" and tool_calls:
                        raise ValueError(
                            "The endpoint returned parsed tool_calls when raw response content was requested"
                        )
                    if not content and not tool_calls:
                        raise ValueError("model response has no content")
                    low_level, actions, response_info = self.model_protocol.parser(
                        response,
                        screen_size=self.screen_size,
                        coordinate_type=self.coordinate_type,
                        thinking=self.thinking,
                    )
                    attempt_actions = list(actions)
                    parsed_info.update(response_info)
                    if low_level.startswith("<Error>"):
                        raise ValueError(low_level)
                if self.validate_python_syntax:
                    _validate_python_actions(actions)
                model_call_record["accepted"] = True
                model_call_record["parsed_actions"] = attempt_actions
                model_calls.append(model_call_record)
                if os.environ.get("OSWORLD_MODEL_IO_LOG", "").strip():
                    _append_agent_io(
                        {
                            **call_log_context,
                            "schema_version": 2,
                            "event": "agent_parse",
                            "timestamp_unix_ns": time.time_ns(),
                            "pid": os.getpid(),
                            "step": step_number,
                            "attempt": parse_attempt,
                            "parse_attempt": parse_attempt,
                            "normalized_model_response": response,
                            "parsed_low_level": low_level,
                            "parsed_actions": actions,
                            "parsed_info": parsed_info,
                        }
                    )
                break
            except OSWorldModelTimeoutError:
                # Transport deadlines are runner/runtime facts, not malformed
                # model output. Do not turn one timed-out call into N parser
                # retries or a synthetic policy outcome.
                raise
            except Exception as exc:  # noqa: BLE001 - malformed model output is retryable.
                last_error = str(exc)
                last_error_type = type(exc).__name__
                last_failure_stage = "response_parse" if model_call_completed else "model_call"
                last_failure_kind = classify_model_failure(exc, model_call_completed=model_call_completed)
                failure_kind_counts[last_failure_kind] = failure_kind_counts.get(last_failure_kind, 0) + 1
                model_call_record["failure_stage"] = last_failure_stage
                model_call_record["failure_kind"] = last_failure_kind
                model_call_record["parse_error"] = last_error
                model_call_record["parsed_actions"] = attempt_actions
                model_calls.append(model_call_record)
                will_retry = attempt + 1 < self.parse_retries
                if last_failure_kind == "context_overflow" and self.context_overflow_policy == "stop":
                    will_retry = False
                    feedback_next = False
                elif last_failure_kind == "context_overflow" and will_retry:
                    # Resending an over-long prompt cannot succeed; parse
                    # feedback would only make it longer. Shrink the live-image
                    # set and rebuild instead, replanning from the entry state.
                    previous_images = int(self.snapshot_window.get("prompt_snapshot_count") or 1)
                    minimum_images = self.history_policy.sink + 1
                    next_budget = max(minimum_images, previous_images - 1)
                    if next_budget < previous_images:
                        image_budget = next_budget
                        self.history_policy_state = entry_policy_state
                        messages = self._messages(instruction, obs, max_images=image_budget)
                        request_messages = messages
                        prompt_shrink_events.append(
                            {
                                "parse_attempt": parse_attempt,
                                "from_images": previous_images,
                                "to_images": int(self.snapshot_window.get("prompt_snapshot_count") or 0),
                                "reason": "context_overflow",
                            }
                        )
                        self.logger.warning(
                            "Context overflow at step %d attempt %d: shrinking live images %d -> %d",
                            step_number,
                            parse_attempt,
                            previous_images,
                            self.snapshot_window.get("prompt_snapshot_count"),
                        )
                    else:
                        # The sink and current observation cannot be removed.
                        # An unchanged rejected request cannot recover by retrying.
                        will_retry = False
                    feedback_next = False
                else:
                    feedback_next = self.parse_error_feedback and will_retry
                if os.environ.get("OSWORLD_MODEL_IO_LOG", "").strip():
                    _append_agent_io(
                        {
                            **call_log_context,
                            "schema_version": 2,
                            "event": "agent_parse_error",
                            "timestamp_unix_ns": time.time_ns(),
                            "pid": os.getpid(),
                            "step": step_number,
                            "attempt": parse_attempt,
                            "parse_attempt": parse_attempt,
                            "normalized_model_response": response,
                            "error_type": type(exc).__name__,
                            "error": repr(exc),
                            "will_retry": will_retry,
                            "retry_feedback_injected_next": feedback_next,
                            "retry_temperature_next": retry_temperature if will_retry else None,
                        }
                    )
                self.logger.warning(
                    "Nemotron response attempt %d/%d failed: %s",
                    attempt + 1,
                    self.parse_retries,
                    exc,
                )
                if feedback_next:
                    request_messages = self._parse_retry_messages(messages, response, last_error)
                if not will_retry:
                    break

        if not model_calls[-1].get("accepted"):
            # Report facts only.  The runner owns rollout termination and the
            # runtime-admission policy decides whether the result is masked.
            # In particular, do not turn malformed sampled output into a
            # synthetic model-authored FAIL action.
            context_limit_stop = last_failure_kind == "context_overflow" and self.context_overflow_policy == "stop"
            parse_failure = {
                "attempt_count": len(model_calls),
                "completed_model_call_count": completed_model_calls,
                "last_failure_stage": last_failure_stage,
                "last_failure_kind": last_failure_kind,
                "failure_kind_counts": dict(failure_kind_counts),
                "prompt_shrink_events": list(prompt_shrink_events),
                "last_error_type": last_error_type,
                "last_error": last_error,
            }
            # Transport failures stay runtime facts for admission to mask.
            # With mask_context_limit, a rollout that still overflows after re-basing
            # is masked rather than trained.
            mask_context_limit = context_limit_stop and self.mask_context_limit
            if (
                self.unterminated_episode_policy == "fail"
                and (context_limit_stop or model_call_completed)
                and not mask_context_limit
            ):
                if self.train_invalid_terminal_call and not context_limit_stop:
                    # Keep the rejected generation in the trained trace so the
                    # episode reward reaches its tokens.
                    model_calls[-1]["loss_member"] = True
                parsed_info.update(
                    {
                        "forced_terminal": "context_limit" if context_limit_stop else "model_response_invalid",
                        "parse_failure": parse_failure,
                    }
                )
                return last_error, ["FAIL"], parsed_info
            parsed_info.update(
                {
                    "agent_outcome": (
                        CONTEXT_LIMIT_STOP_REASON if context_limit_stop else MODEL_FAILURE_OUTCOMES[last_failure_kind]
                    ),
                    "agent_outcome_family": "policy_stop" if context_limit_stop else "model_response_invalid",
                    "stop_rollout": True,
                    # Admission needs the terminal attempt's fact. An earlier
                    # malformed sample must not hide a later transport failure.
                    "model_call_completed": model_call_completed,
                    "parse_failure": parse_failure,
                }
            )
            return last_error, [], parsed_info

        # A step that recovered after shrinking its prompt still consumed extra
        # sampling and rendered a smaller history than the policy asked for.
        # Record that on the successful step too, otherwise the only trace of a
        # server rejection would be on rollouts that died -- which is exactly
        # how twenty HTTP 400s went missing from a whole benchmark release.
        # Emitted only when non-empty, so the clean path keeps its byte shape.
        if prompt_shrink_events:
            parsed_info["prompt_shrink_events"] = list(prompt_shrink_events)
        if failure_kind_counts:
            parsed_info["failure_kind_counts"] = dict(failure_kind_counts)

        actions = [self._scale_windows_scroll(action) for action in actions]
        self.observations.append(obs)
        self.actions.append(low_level)
        # The returned evidence may contain several full prompts and images.
        # Keep parser semantics for explicit compaction summaries and retain
        # the accepted served output for exact replay inside the live window.
        history_entry = {key: value for key, value in parsed_info.items() if key != "model_calls"}
        history_entry["raw_output"] = self._served_assistant_output(response)
        self.cots.append(history_entry)

        if (
            self.unterminated_episode_policy == "fail"
            and len(self.actions) >= self.max_steps
            and not any(action in {"DONE", "FAIL"} for action in actions)
        ):
            actions = ["FAIL"]
            parsed_info["forced_terminal"] = "max_steps"

        return content, actions, parsed_info


class NemotronV3NanoOmniAgent(OSWorldProtocolAgent):
    """Compatibility entrypoint for the unchanged Nano Omni Markdown protocol."""
