# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in canonical Nemotron OSWorld system prompts and response parser."""

from __future__ import annotations

import ast
import json
import logging
import re
import traceback
from copy import deepcopy
from typing import Any


logger = logging.getLogger("nemo_gym.osworld_agent.canonical_prompt_parser")


def _normalize_provider_reasoning_response(response: dict[str, Any]) -> dict[str, Any]:
    """Return a parser-ready copy with one clean reasoning field."""
    normalized = dict(response)
    content = str(response.get("content") or "").strip()
    reasoning = str(response.get("reasoning_content") or response.get("reasoning") or "").strip()
    reasoning = reasoning.replace("◁think▷", "<think>").replace("◁/think▷", "</think>")
    closing_index = reasoning.rfind("</think>")
    if closing_index >= 0:
        reasoning_suffix = reasoning[closing_index + len("</think>") :].strip()
        reasoning = reasoning[:closing_index]
        if not content and reasoning_suffix:
            content = reasoning_suffix
    reasoning = reasoning.replace("<think>", "").replace("</think>", "").strip()
    normalized["content"] = content
    normalized["reasoning_content"] = reasoning
    return normalized


CANONICAL_CUA_TOOL_SCHEMAS = [
    {
        "name": "exec_py",
        "description": (
            "Execute Python source for desktop GUI control. Use pyautogui for mouse and keyboard actions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code_block": {
                    "type": "string",
                    "description": (
                        "Python source to execute. Pyautogui mouse coordinates "
                        "must be direct literal numeric normalized floating "
                        "point x/y values in [0, 1] relative to the current "
                        "screenshot, with origin at the top-left corner. Do "
                        "not emit pixel coordinates, variables/expressions for "
                        "x/y, or 0..1000 grid coordinates."
                    ),
                },
            },
            "required": ["code_block"],
        },
    },
    {
        "name": "computer.wait",
        "description": (
            "Make the computer wait for 20 seconds for installation, running "
            "code, page loading, or other asynchronous desktop state changes."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "computer.terminate",
        "description": (
            "Terminate the current task and report its completion status. Use "
            "failure only when decisive evidence shows that the requested outcome "
            "is infeasible in the current environment."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "enum": ["success", "failure"],
                    "description": (
                        "The status of the task. failure means proven infeasible, "
                        "not merely stuck, unfamiliar, or out of steps."
                    ),
                },
                "answer": {
                    "type": "string",
                    "description": (
                        "The answer of the task, or the decisive evidence for failure when status is failure."
                    ),
                },
            },
            "required": ["status"],
        },
    },
]


def _hf_tojson(value: object) -> str:
    return json.dumps(value, sort_keys=True)


def _render_extra_keys(json_dict: dict[str, Any], handled_keys: set[str]) -> str:
    rendered = []
    for json_key, value in json_dict.items():
        if json_key in handled_keys:
            continue
        if isinstance(value, dict) or (isinstance(value, list) and not isinstance(value, str)):
            rendered.append(f"\n<{json_key}>{_hf_tojson(value)}</{json_key}>")
        else:
            rendered.append(f"\n<{json_key}>{value}</{json_key}>")
    return "".join(rendered)


def _render_hf_tools_preamble(tools: list[dict[str, Any]] | None = None) -> str:
    tool_schemas = deepcopy(CANONICAL_CUA_TOOL_SCHEMAS if tools is None else tools)
    parts = [
        "# Tools\n\nYou have access to the following functions:\n\n",
        "<tools>",
    ]
    for raw_tool in tool_schemas:
        tool = raw_tool.get("function") if isinstance(raw_tool.get("function"), dict) else raw_tool
        name = str(tool.get("name", ""))
        parts.append(f"\n<function>\n<name>{name}</name>")
        description = tool.get("description")
        if description is not None:
            parts.append(f"\n<description>{str(description).strip()}</description>")
        parts.append("\n<parameters>")
        parameters = tool.get("parameters")
        if isinstance(parameters, dict):
            properties = parameters.get("properties")
            if isinstance(properties, dict):
                for param_name, param_fields in properties.items():
                    if not isinstance(param_fields, dict):
                        continue
                    parts.append("\n<parameter>")
                    parts.append(f"\n<name>{param_name}</name>")
                    if "type" in param_fields:
                        parts.append(f"\n<type>{param_fields['type']}</type>")
                    if "description" in param_fields:
                        parts.append(f"\n<description>{str(param_fields['description']).strip()}</description>")
                    if "enum" in param_fields:
                        parts.append(f"\n<enum>{_hf_tojson(param_fields['enum'])}</enum>")
                    parts.append(
                        _render_extra_keys(
                            param_fields,
                            {"name", "type", "description", "enum"},
                        )
                    )
                    parts.append("\n</parameter>")
            parts.append(_render_extra_keys(parameters, {"type", "properties", "required"}))
            if "required" in parameters:
                parts.append(f"\n<required>{_hf_tojson(parameters['required'])}</required>")
        parts.append("\n</parameters>")
        parts.append(
            _render_extra_keys(
                tool,
                {"type", "name", "description", "parameters"},
            )
        )
        parts.append("\n</function>")
    parts.append("\n</tools>")
    parts.append(
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "<parameter=example_parameter_2>\n"
        "This is the value for the second parameter\n"
        "that can span\n"
        "multiple lines\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "<IMPORTANT>\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        "</IMPORTANT>"
    )
    return "".join(parts)


def _simulate_hf_tools_system_prompt(system_prompt: str) -> str:
    return f"{system_prompt.strip()}\n\n{_render_hf_tools_preamble()}".strip()


SYSTEM_PROMPT_THINKING_HF_TOOLS = _simulate_hf_tools_system_prompt("""
You are a GUI agent. You are given an instruction, a screenshot of the screen and your previous interactions with the computer. You need to perform a series of actions to complete the task. The password of the computer is {password}.

For each step:
- Put private reasoning in the assistant reasoning field, which is serialized as <think>...</think>.
- Write a concise human-readable action summary before any function call.
- Use exec_py for executable Python source.
- For pyautogui mouse actions, coordinates must be direct literal numeric normalized floating point x/y values in [0, 1] relative to the current screenshot, with origin at the top-left corner. Do not emit pixel coordinates, variables/expressions for x/y, or 0..1000 grid coordinates.
- Use computer.wait when the correct next step is to wait, and use computer.terminate when the task should end.
- Declare failure only when the screenshot and interaction history provide decisive evidence that the requested outcome is intrinsically infeasible in the current environment, such as unavailable required hardware, resource, account, or file; an unsupported required feature; contradictory requirements; or a hard permission or policy block.
- Do not declare failure merely because an action failed, the UI is unfamiliar, you are stuck, or the step budget is low. Once infeasibility is proven, call computer.terminate with status failure and put the evidence-based reason in answer. Do not fabricate success or install software or extensions unless the task permits it.
""")

SYSTEM_PROMPT_NON_THINKING_HF_TOOLS = _simulate_hf_tools_system_prompt("""
You are a GUI agent. You are given an instruction, a screenshot of the screen and your previous interactions with the computer. You need to perform a series of actions to complete the task. The password of the computer is {password}.

For each step:
- Write a concise human-readable action summary before any function call.
- Use exec_py for executable Python source.
- For pyautogui mouse actions, coordinates must be direct literal numeric normalized floating point x/y values in [0, 1] relative to the current screenshot, with origin at the top-left corner. Do not emit pixel coordinates, variables/expressions for x/y, or 0..1000 grid coordinates.
- Use computer.wait when the correct next step is to wait, and use computer.terminate when the task should end.
- Declare failure only when the screenshot and interaction history provide decisive evidence that the requested outcome is intrinsically infeasible in the current environment, such as unavailable required hardware, resource, account, or file; an unsupported required feature; contradictory requirements; or a hard permission or policy block.
- Do not declare failure merely because an action failed, the UI is unfamiliar, you are stuck, or the step budget is low. Once infeasibility is proven, call computer.terminate with status failure and put the evidence-based reason in answer. Do not fabricate success or install software or extensions unless the task permits it.
""")

SYSTEM_PROMPT_THINKING_LEGACY = """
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

SYSTEM_PROMPT_NON_THINKING_LEGACY = """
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

SYSTEM_PROMPT_THINKING = SYSTEM_PROMPT_THINKING_HF_TOOLS
SYSTEM_PROMPT_NON_THINKING = SYSTEM_PROMPT_NON_THINKING_HF_TOOLS

TEXT_HISTORY_TEMPLATE = "## Thought:\n{thought}\n\n## Action:\n{action}\n"

ASSISTANT_HISTORY_TEMPLATE_THINKING = "<think>\n{thought}\n</think>\n## Action:\n{action}\n"
ASSISTANT_HISTORY_TEMPLATE_NON_THINKING = "## Thought:\n{thought}\n\n## Action:\n{action}\n"


def _parse_xml_tool_call(input_string: str) -> tuple[str, str, dict[str, str]] | None:
    match = re.search(
        r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
        input_string,
        flags=re.DOTALL,
    )
    if not match:
        return None
    tool_name = match.group(1).strip()
    body = match.group(2)
    params = {
        param_match.group(1).strip(): param_match.group(2).strip()
        for param_match in re.finditer(
            r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
            body,
            flags=re.DOTALL,
        )
    }
    action_text = input_string[: match.start()].strip()
    if "</think>" in action_text:
        action_text = action_text.split("</think>")[-1].strip()
    action_text = _clean_action_text(action_text)
    return action_text, tool_name, params


def _py_string_literal(value: str) -> str:
    return repr(value)


def _legacy_action_section(input_string: str) -> str:
    action_match = re.search(
        r"^\s*##\s*Action\s*:?[ \t]*(.*?)(?=^\s*##|\Z)",
        input_string,
        re.DOTALL | re.MULTILINE,
    )
    if action_match:
        return action_match.group(1).strip()
    return ""


def _clean_action_text(action_text: str) -> str:
    legacy_action = _legacy_action_section(action_text)
    if legacy_action:
        return legacy_action
    return action_text.strip()


def _pyautogui_call(function_name: str, args: list[str], kwargs: dict[str, str]) -> str:
    rendered_args = list(args)
    for name, value in kwargs.items():
        if value:
            rendered_args.append(f"{name}={value}")
    return f"pyautogui.{function_name}({', '.join(rendered_args)})"


_PY_NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?$")


def _literal_number_param(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = str(value).strip()
    if not _PY_NUMERIC_LITERAL_RE.match(stripped):
        return None
    return stripped


def _required_number_param(params: dict[str, str], name: str) -> str | None:
    return _literal_number_param(params.get(name))


def _optional_number_param(params: dict[str, str], *names: str) -> str:
    for name in names:
        value = _literal_number_param(params.get(name))
        if value is not None:
            return value
    return ""


def _optional_string_param(params: dict[str, str], *names: str) -> str:
    for name in names:
        value = params.get(name)
        if value not in {None, ""}:
            return _py_string_literal(str(value))
    return ""


def _apply_scroll_direction(clicks: str, direction: str, *, horizontal: bool) -> str:
    normalized_direction = direction.strip().lower()
    if not normalized_direction:
        return clicks

    if horizontal:
        negative_directions = {"left", "backward", "backwards"}
        positive_directions = {"right", "forward", "forwards"}
    else:
        negative_directions = {"down", "backward", "backwards"}
        positive_directions = {"up", "forward", "forwards"}

    stripped_clicks = clicks.strip()
    magnitude = stripped_clicks[1:] if stripped_clicks[:1] in {"+", "-"} else stripped_clicks
    if normalized_direction in negative_directions:
        return f"-{magnitude}"
    if normalized_direction in positive_directions:
        return magnitude
    return clicks


def _computer_tool_call_to_pyautogui(
    tool_name: str,
    params: dict[str, str],
) -> str | None:
    normalized_tool_name = tool_name.strip()
    if normalized_tool_name.startswith("pyautogui."):
        normalized_tool_name = normalized_tool_name.removeprefix("pyautogui.")
    bare_mouse_tools = {
        "click": "click",
        "double_click": "doubleClick",
        "doubleClick": "doubleClick",
        "right_click": "rightClick",
        "rightClick": "rightClick",
        "middle_click": "middleClick",
        "middleClick": "middleClick",
        "move": "moveTo",
        "move_to": "moveTo",
        "moveTo": "moveTo",
        "drag": "dragTo",
        "drag_to": "dragTo",
        "dragTo": "dragTo",
        "mouse_down": "mouseDown",
        "mouseDown": "mouseDown",
        "mouse_up": "mouseUp",
        "mouseUp": "mouseUp",
    }
    mouse_tools = {
        "computer.click": "click",
        "computer.double_click": "doubleClick",
        "computer.doubleClick": "doubleClick",
        "computer.right_click": "rightClick",
        "computer.rightClick": "rightClick",
        "computer.move": "moveTo",
        "computer.move_to": "moveTo",
        "computer.moveTo": "moveTo",
        "computer.drag": "dragTo",
        "computer.drag_to": "dragTo",
        "computer.dragTo": "dragTo",
        "computer.mouse_down": "mouseDown",
        "computer.mouseDown": "mouseDown",
        "computer.mouse_up": "mouseUp",
        "computer.mouseUp": "mouseUp",
        **bare_mouse_tools,
    }
    if normalized_tool_name in mouse_tools:
        x = _required_number_param(params, "x")
        y = _required_number_param(params, "y")
        if x is None or y is None:
            return None
        kwargs = {
            "clicks": _optional_number_param(params, "clicks", "count"),
            "interval": _optional_number_param(params, "interval"),
            "button": _optional_string_param(params, "button"),
            "duration": _optional_number_param(params, "duration"),
        }
        return _pyautogui_call(mouse_tools[normalized_tool_name], [x, y], kwargs)

    if normalized_tool_name in {
        "computer.scroll",
        "computer.vscroll",
        "scroll",
        "vscroll",
    }:
        clicks = _optional_number_param(params, "clicks", "amount", "delta")
        if not clicks:
            return None
        clicks = _apply_scroll_direction(
            clicks,
            params.get("direction", ""),
            horizontal=False,
        )
        kwargs = {
            "x": _optional_number_param(params, "x"),
            "y": _optional_number_param(params, "y"),
        }
        return _pyautogui_call("scroll", [clicks], kwargs)

    if normalized_tool_name in {
        "computer.hscroll",
        "computer.horizontal_scroll",
        "hscroll",
    }:
        clicks = _optional_number_param(params, "clicks", "amount", "delta")
        if not clicks:
            return None
        clicks = _apply_scroll_direction(
            clicks,
            params.get("direction", ""),
            horizontal=True,
        )
        kwargs = {
            "x": _optional_number_param(params, "x"),
            "y": _optional_number_param(params, "y"),
        }
        return _pyautogui_call("hscroll", [clicks], kwargs)

    if normalized_tool_name in {
        "computer.type",
        "computer.typewrite",
        "computer.write",
        "type",
        "typewrite",
        "write",
    }:
        text = params.get(
            "text",
            params.get(
                "content",
                params.get("message", params.get("command", params.get("code", ""))),
            ),
        )
        if not text:
            return None
        return f"pyautogui.typewrite({_py_string_literal(text)}, interval=0.01)"

    if normalized_tool_name in {"computer.press", "computer.key", "press", "key"}:
        key = params.get("key", params.get("name", ""))
        if not key:
            return None
        return f"pyautogui.press({_py_string_literal(key)})"

    if normalized_tool_name in {"computer.hotkey", "hotkey"}:
        raw_keys = params.get("keys", params.get("key", ""))
        if not raw_keys:
            return None
        try:
            parsed_keys = json.loads(raw_keys)
            if isinstance(parsed_keys, list):
                keys = [str(key) for key in parsed_keys]
            else:
                keys = [str(parsed_keys)]
        except json.JSONDecodeError:
            keys = [part.strip() for part in re.split(r"[,+]", raw_keys) if part.strip()]
        if not keys:
            return None
        rendered_keys = ", ".join(_py_string_literal(key) for key in keys)
        return f"pyautogui.hotkey({rendered_keys})"

    return None


def _xml_tool_call_to_code(
    input_string: str,
) -> tuple[str, list[str], dict[str, str]] | None:
    parsed = _parse_xml_tool_call(input_string)
    if parsed is None:
        return None
    action_text, tool_name, params = parsed
    if tool_name == "exec_py":
        code_block = params.get("code_block", "")
        if "<parameter=" in code_block:
            nested_params = _parse_loose_parameters(code_block)
            code_block = nested_params.get("code", code_block)
            code_block = re.sub(
                r"^\s*<parameter=code>\s*",
                "",
                code_block,
                flags=re.DOTALL,
            )
        if not code_block.strip():
            return (
                "<Error>: exec_py missing required code_block parameter",
                ["FAIL"],
                {
                    "action": action_text,
                    "code": "FAIL",
                    "tool_name": tool_name,
                    "termination_source": "parser_error",
                },
            )
        return (
            action_text,
            [code_block],
            {
                "action": action_text,
                "original_code": code_block,
                "code": code_block,
                "tool_name": tool_name,
            },
        )
    if tool_name == "computer.wait":
        return (
            action_text or "Wait.",
            ["WAIT"],
            {
                "action": action_text or "Wait.",
                "code": "WAIT",
                "tool_name": tool_name,
            },
        )
    if tool_name == "computer.terminate":
        status = params.get("status", "").lower()
        if status in {"success", "succeeded", "done"}:
            code = "DONE"
        elif status in {"failure", "failed", "fail"}:
            code = "FAIL"
        else:
            return (
                f"<Error>: computer.terminate has unsupported status: {status!r}",
                ["FAIL"],
                {
                    "action": action_text,
                    "code": "FAIL",
                    "tool_name": tool_name,
                    "status": status,
                    "termination_source": "parser_error",
                },
            )
        return (
            action_text or code,
            [code],
            {
                "action": action_text or code,
                "code": code,
                "tool_name": tool_name,
                "status": status,
                "termination_source": "model_explicit",
            },
        )
    pyautogui_code = _computer_tool_call_to_pyautogui(tool_name, params)
    if pyautogui_code is not None:
        return (
            action_text or tool_name,
            [pyautogui_code],
            {
                "action": action_text or tool_name,
                "original_code": pyautogui_code,
                "code": pyautogui_code,
                "tool_name": tool_name,
            },
        )
    return (
        f"<Error>: unsupported tool call: {tool_name}",
        ["FAIL"],
        {
            "action": action_text,
            "code": "FAIL",
            "tool_name": tool_name,
            "termination_source": "parser_error",
        },
    )


_COORDINATE_NUMBER_RE = r"[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?"


def _parse_loose_parameters(input_string: str) -> dict[str, str]:
    return {
        param_match.group(1).strip(): param_match.group(2).strip()
        for param_match in re.finditer(
            r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
            input_string,
            flags=re.DOTALL,
        )
    }


def _parse_loose_coordinate_pair(input_string: str) -> tuple[str, str] | None:
    point_match = re.search(
        rf"<point>\s*\[?\s*\(?\s*({_COORDINATE_NUMBER_RE})\s*,\s*"
        rf"({_COORDINATE_NUMBER_RE})\s*\)?\s*\]?\s*</point>",
        input_string,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if point_match:
        return point_match.group(1), point_match.group(2)

    coordinate_match = re.search(
        rf"(?:^|\n)\s*(?:##\s*)?coordinates?\s*:?[^\n\r\[\(]*[\[\(]\s*"
        rf"({_COORDINATE_NUMBER_RE})\s*,\s*({_COORDINATE_NUMBER_RE})",
        input_string,
        flags=re.IGNORECASE,
    )
    if coordinate_match:
        return coordinate_match.group(1), coordinate_match.group(2)

    return None


def _infer_pyautogui_mouse_function(action_text: str) -> str:
    lowered = action_text.lower()
    if "right-click" in lowered or "right click" in lowered:
        return "rightClick"
    if "middle-click" in lowered or "middle click" in lowered:
        return "middleClick"
    if "double-click" in lowered or "double click" in lowered:
        return "doubleClick"
    if "triple-click" in lowered or "triple click" in lowered:
        return "tripleClick"
    if "drag" in lowered:
        return "dragTo"
    if "move" in lowered:
        return "moveTo"
    return "click"


def _infer_key_press_from_action(action_text: str) -> str | None:
    lowered = action_text.lower()
    key_patterns = (
        (r"\bpress (?:the )?(?:enter|return)\b", "enter"),
        (r"\bpress (?:the )?tab\b", "tab"),
        (r"\bpress (?:the )?(?:escape|esc)\b", "esc"),
        (r"\bpress (?:the )?backspace\b", "backspace"),
        (r"\bpress (?:the )?delete\b", "delete"),
    )
    for pattern, key in key_patterns:
        if re.search(pattern, lowered):
            return key
    return None


def _infer_typewrite_from_action(action_text: str) -> str | None:
    if not re.search(r"\btype\b", action_text, flags=re.IGNORECASE):
        return None
    quoted_text = re.search(r"""type\s+["']([^"']+)["']""", action_text, re.IGNORECASE)
    if quoted_text:
        return quoted_text.group(1)
    return None


def _infer_wait_from_action(action_text: str) -> bool:
    return bool(re.search(r"\bwait\b", action_text, flags=re.IGNORECASE))


def _loose_pyautogui_call_to_code(input_string: str) -> str | None:
    match = re.search(
        r"pyautogui\.(click|rightClick|middleClick|doubleClick|tripleClick|"
        r"moveTo|dragTo|mouseDown|mouseUp|scroll|hscroll|vscroll|press|"
        r"typewrite|write|hotkey)\(([^)]*)\)",
        input_string,
        flags=re.DOTALL,
    )
    if not match:
        return None
    return f"pyautogui.{match.group(1)}({match.group(2).strip()})"


def _extract_balanced_python_call(input_string: str, start: int) -> str | None:
    open_index = input_string.find("(", start)
    if open_index == -1:
        return None

    depth = 0
    quote = ""
    triple_quote = False
    escaped = False
    index = open_index
    while index < len(input_string):
        char = input_string[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\" and not triple_quote:
                escaped = True
            elif triple_quote and input_string.startswith(quote * 3, index):
                quote = ""
                triple_quote = False
                index += 2
            elif not triple_quote and char == quote:
                quote = ""
        else:
            if input_string.startswith('"""', index) or input_string.startswith(
                "'''",
                index,
            ):
                quote = input_string[index]
                triple_quote = True
                index += 2
            elif char in {'"', "'"}:
                quote = char
                triple_quote = False
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return input_string[start : index + 1]
        index += 1
    return None


def _ast_keyword(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _ast_source_literal_number(call_source: str, node: ast.AST | None) -> str | None:
    if node is None:
        return None
    source = ast.get_source_segment(call_source, node)
    if source is None:
        return None
    return _literal_number_param(source)


def _ast_literal_string(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _ast_string_arg(call: ast.Call, *names: str) -> str | None:
    if call.args:
        value = _ast_literal_string(call.args[0])
        if value is not None:
            return value
    for name in names:
        value = _ast_literal_string(_ast_keyword(call, name))
        if value is not None:
            return value
    return None


def _loose_computer_call_to_code(input_string: str) -> str | None:
    for match in re.finditer(r"\bcomputer\.(\w+)\s*\(", input_string):
        call_source = _extract_balanced_python_call(input_string, match.start())
        if call_source is None:
            continue
        try:
            parsed = ast.parse(call_source, mode="eval")
        except SyntaxError:
            continue
        call = parsed.body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        if not isinstance(call.func.value, ast.Name) or call.func.value.id != "computer":
            continue

        function_name = call.func.attr
        if function_name in {"type", "write", "typewrite"}:
            text = _ast_string_arg(call, "text", "content", "message")
            if text is None:
                continue
            interval = _ast_source_literal_number(
                call_source,
                _ast_keyword(call, "interval"),
            )
            return _pyautogui_call(
                "typewrite",
                [_py_string_literal(text)],
                {"interval": interval or "0.01"},
            )
        if function_name in {"press", "key"}:
            key = _ast_string_arg(call, "key", "name")
            if key is None:
                continue
            return f"pyautogui.press({_py_string_literal(key)})"
        if function_name == "hotkey":
            keys: list[str] = []
            for arg in call.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    keys.append(arg.value)
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    for elt in arg.elts:
                        value = _ast_literal_string(elt)
                        if value is not None:
                            keys.append(value)
            keyword_keys = _ast_keyword(call, "keys")
            if isinstance(keyword_keys, (ast.List, ast.Tuple)):
                for elt in keyword_keys.elts:
                    value = _ast_literal_string(elt)
                    if value is not None:
                        keys.append(value)
            elif isinstance(keyword_keys, ast.Constant) and isinstance(
                keyword_keys.value,
                str,
            ):
                keys.extend(part.strip() for part in re.split(r"[,+]", keyword_keys.value) if part.strip())
            if not keys:
                continue
            rendered_keys = ", ".join(_py_string_literal(key) for key in keys)
            return f"pyautogui.hotkey({rendered_keys})"
        if function_name in {"scroll", "vscroll", "hscroll", "horizontal_scroll"}:
            clicks = (
                _ast_source_literal_number(
                    call_source,
                    call.args[0] if call.args else None,
                )
                or _ast_source_literal_number(call_source, _ast_keyword(call, "clicks"))
                or _ast_source_literal_number(call_source, _ast_keyword(call, "amount"))
                or _ast_source_literal_number(call_source, _ast_keyword(call, "delta"))
            )
            if clicks is None:
                continue
            direction = _ast_literal_string(_ast_keyword(call, "direction")) or ""
            horizontal = function_name in {"hscroll", "horizontal_scroll"}
            clicks = _apply_scroll_direction(clicks, direction, horizontal=horizontal)
            pyautogui_function = "hscroll" if horizontal else "scroll"
            return _pyautogui_call(pyautogui_function, [clicks], {})
    return None


def _loose_termination_to_code(
    input_string: str,
    action_text: str,
) -> tuple[str, list[str], dict[str, str]] | None:
    lowered = input_string.lower()
    status_match = re.search(
        r"<status>\s*([^<\s]+)\s*</status>",
        input_string,
        flags=re.IGNORECASE,
    )
    if status_match is None and "computer.terminate" in lowered:
        status_match = re.search(
            r"status\s*=\s*[\"']?([A-Za-z_]+)[\"']?",
            input_string,
            flags=re.IGNORECASE,
        )

    status = status_match.group(1).strip().lower() if status_match else ""
    if status in {"success", "succeeded", "done"}:
        code = "DONE"
    elif status in {"failure", "failed", "fail"}:
        code = "FAIL"
    elif re.search(
        r"\b(?:task (?:is|has been) complete|completed successfully|"
        r"task is complete)\b",
        lowered,
    ):
        status = "success"
        code = "DONE"
    else:
        return None

    return (
        action_text or code,
        [code],
        {
            "action": action_text or code,
            "code": code,
            "tool_name": "computer.terminate",
            "status": status,
            "termination_source": "model_explicit",
        },
    )


def _loose_toolish_response_to_code(
    input_string: str,
) -> tuple[str, list[str], dict[str, str]] | None:
    action_text = _clean_action_text(input_string)

    termination = _loose_termination_to_code(input_string, action_text)
    if termination is not None:
        return termination

    raw_pyautogui_code = _loose_pyautogui_call_to_code(input_string)
    if raw_pyautogui_code is not None:
        return (
            action_text or raw_pyautogui_code,
            [raw_pyautogui_code],
            {
                "action": action_text or raw_pyautogui_code,
                "original_code": raw_pyautogui_code,
                "code": raw_pyautogui_code,
                "tool_name": "loose.pyautogui",
            },
        )

    raw_computer_code = _loose_computer_call_to_code(input_string)
    if raw_computer_code is not None:
        return (
            action_text or raw_computer_code,
            [raw_computer_code],
            {
                "action": action_text or raw_computer_code,
                "original_code": raw_computer_code,
                "code": raw_computer_code,
                "tool_name": "loose.computer",
            },
        )

    key = _infer_key_press_from_action(action_text)
    if key is not None:
        code = f"pyautogui.press({_py_string_literal(key)})"
        return (
            action_text or key,
            [code],
            {
                "action": action_text or key,
                "original_code": code,
                "code": code,
                "tool_name": "loose.press",
            },
        )

    text = _infer_typewrite_from_action(action_text)
    if text is not None:
        code = f"pyautogui.typewrite({_py_string_literal(text)}, interval=0.01)"
        return (
            action_text or text,
            [code],
            {
                "action": action_text or text,
                "original_code": code,
                "code": code,
                "tool_name": "loose.typewrite",
            },
        )

    params = _parse_loose_parameters(input_string)
    if re.search(r"\btype\b", action_text, flags=re.IGNORECASE):
        for name in ("text", "content", "code", "command"):
            value = params.get(name)
            if value not in {None, ""}:
                code = f"pyautogui.typewrite({_py_string_literal(value)}, interval=0.01)"
                return (
                    action_text or value,
                    [code],
                    {
                        "action": action_text or value,
                        "original_code": code,
                        "code": code,
                        "tool_name": "loose.typewrite",
                    },
                )

    x = _literal_number_param(params.get("x"))
    y = _literal_number_param(params.get("y"))
    x0 = _literal_number_param(params.get("x0"))
    y0 = _literal_number_param(params.get("y0"))
    x1 = _literal_number_param(params.get("x1"))
    y1 = _literal_number_param(params.get("y1"))
    if (
        x0 is not None
        and y0 is not None
        and x1 is not None
        and y1 is not None
        and re.search(r"\bdrag\b", action_text, flags=re.IGNORECASE)
    ):
        code = "\n".join(
            [
                _pyautogui_call("moveTo", [x0, y0], {}),
                _pyautogui_call(
                    "dragTo",
                    [x1, y1],
                    {"duration": _optional_number_param(params, "duration") or "0.5"},
                ),
            ]
        )
        return (
            action_text or "Drag.",
            [code],
            {
                "action": action_text or "Drag.",
                "original_code": code,
                "code": code,
                "tool_name": "loose.drag",
            },
        )
    if x is None or y is None:
        coordinate_pair = _parse_loose_coordinate_pair(input_string)
        if coordinate_pair is not None:
            x, y = coordinate_pair

    if x is None or y is None:
        if _infer_wait_from_action(action_text):
            return (
                action_text or "Wait.",
                ["WAIT"],
                {
                    "action": action_text or "Wait.",
                    "code": "WAIT",
                    "tool_name": "loose.wait",
                },
            )
        return None

    function_name = _infer_pyautogui_mouse_function(action_text)
    kwargs = {
        "button": _optional_string_param(params, "button"),
        "duration": _optional_number_param(params, "duration"),
    }
    code = _pyautogui_call(function_name, [x, y], kwargs)
    return (
        action_text or function_name,
        [code],
        {
            "action": action_text or function_name,
            "original_code": code,
            "code": code,
            "tool_name": f"loose.{function_name}",
        },
    )


def _uses_pyautogui_alias_or_from_import(code: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "pyautogui" and alias.asname is not None:
                    return True
        elif isinstance(node, ast.ImportFrom) and node.module == "pyautogui":
            return True
        elif _is_pyautogui_assignment_alias(node):
            return True
        elif isinstance(node, ast.For) and _target_contains_name(node.target):
            if _value_contains_pyautogui_alias_source(node.iter):
                return True
    if _has_unsupported_pyautogui_module_value(tree):
        return True
    return False


def _is_pyautogui_assignment_alias(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return any(_assignment_binds_pyautogui_alias(target, node.value) for target in node.targets)
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        return _value_is_pyautogui_alias_source(node.value)
    if isinstance(node, ast.NamedExpr):
        return _value_is_pyautogui_alias_source(node.value)
    return False


def _assignment_binds_pyautogui_alias(target: ast.AST, value: ast.AST) -> bool:
    if _value_is_pyautogui_alias_source(value):
        return _target_contains_name(target)
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        if _target_contains_name(target) and _value_contains_pyautogui_alias_source(value):
            return True
        return any(
            _assignment_binds_pyautogui_alias(target_item, value_item)
            for target_item, value_item in zip(target.elts, value.elts, strict=False)
        )
    return False


def _target_contains_name(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Starred):
        return _target_contains_name(node.value)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_target_contains_name(item) for item in node.elts)
    return False


def _value_contains_pyautogui_alias_source(node: ast.AST) -> bool:
    if _value_is_pyautogui_alias_source(node):
        return True
    if isinstance(node, ast.Starred):
        return _value_contains_pyautogui_alias_source(node.value)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_value_contains_pyautogui_alias_source(item) for item in node.elts)
    return False


def _value_is_pyautogui_alias_source(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "pyautogui"
    return isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "pyautogui"


def _has_unsupported_pyautogui_module_value(tree: ast.AST) -> bool:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    for node in ast.walk(tree):
        if not _is_loaded_pyautogui_name(node):
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Attribute) and parent.value is node:
            grandparent = parents.get(id(parent))
            if isinstance(grandparent, ast.Call) and grandparent.func is parent and not parent.attr.startswith("__"):
                continue
        return True
    return False


def _is_loaded_pyautogui_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "pyautogui" and isinstance(node.ctx, ast.Load)


def _project_coordinates(
    pyautogui_code_relative_coordinates,
    screen_width,
    screen_height,
    coordinate_type="relative",
    coordinate_normalizer: str = "new",
):
    if coordinate_normalizer == "legacy":
        return project_coordinate_to_absolute_scale_legacy(
            pyautogui_code_relative_coordinates,
            screen_width=screen_width,
            screen_height=screen_height,
            coordinate_type=coordinate_type,
        )
    if coordinate_normalizer == "new":
        return project_coordinate_to_absolute_scale(
            pyautogui_code_relative_coordinates,
            screen_width=screen_width,
            screen_height=screen_height,
            coordinate_type=coordinate_type,
        )
    raise ValueError(f"coordinate_normalizer must be one of: legacy, new; got {coordinate_normalizer!r}")


def _parser_error_result(
    message: str,
    sections: dict[str, Any],
) -> tuple[str, list[str], dict[str, Any]]:
    sections["code"] = "FAIL"
    sections["termination_source"] = "parser_error"
    return message, ["FAIL"], sections


def _parse_response_to_cot_and_action_legacy(
    response,
    screen_size,
    coordinate_type,
    thinking: bool,
    coordinate_normalizer: str = "legacy",
) -> tuple[str, list[str], dict]:
    """Parse response including Thought (via <think> tags or ## Thought), Action and code block"""
    logger.warning(f"Response: {response}")
    input_string = response["content"].lstrip()

    sections = {}
    try:
        if thinking:
            if "reasoning_content" in response:
                sections["thought"] = response["reasoning_content"].strip()
            else:
                sections["thought"] = response.get("reasoning", "").strip()
            logger.info(f"Extracted thought (thinking): {sections['thought']}")
            m = re.search(r"^##\s*Action\b", input_string, flags=re.MULTILINE)
            if m:
                input_string = input_string[m.start() :]
        else:
            thought = re.search(
                r"^##\s*Thought\s*:?[\n\r]+(.*?)(?=^##\s*Action:|^##|\Z)",
                input_string,
                re.DOTALL | re.MULTILINE,
            )
            if thought:
                sections["thought"] = thought.group(1).strip()
            else:
                sections["thought"] = ""

            logger.info(f"Extracted thought (non-thinking): {sections['thought']}")

        action_match = re.search(
            r"^\s*##\s*Action\s*:?\s*[\n\r]+(.*?)(?=^\s*##|\Z)",
            input_string,
            re.DOTALL | re.MULTILINE,
        )
        if action_match:
            action = action_match.group(1).strip()
            sections["action"] = action.strip()

        code_blocks = re.findall(
            r"```(?:code|python)?\s*(.*?)\s*```",
            input_string,
            re.DOTALL | re.IGNORECASE,
        )
        if not code_blocks:
            logger.error("No code blocks found in the input string")
            return _parser_error_result(
                f"<Error>: no code blocks found in the input string: {input_string}",
                sections,
            )

        code_block = code_blocks[-1].strip()
        sections["original_code"] = code_block

        if "computer.wait" in code_block.lower():
            sections["code"] = "WAIT"
            return sections["action"], ["WAIT"], sections
        elif "computer.terminate" in code_block.lower():
            lower_block = code_block.lower()
            if ("failure" in lower_block) or ("fail" in lower_block):
                sections["code"] = "FAIL"
                sections["status"] = "failure"
                sections["termination_source"] = "model_explicit"
                return code_block, ["FAIL"], sections
            elif "success" in lower_block:
                sections["code"] = "DONE"
                sections["status"] = "success"
                sections["termination_source"] = "model_explicit"
                return code_block, ["DONE"], sections
            else:
                logger.error("Terminate action found but no specific status provided in code block")
                return _parser_error_result(
                    f"<Error>: terminate action found but no specific status provided in code block: {input_string}",
                    sections,
                )

        corrected_code = code_block
        sections["code"] = corrected_code
        sections["code"] = _project_coordinates(
            corrected_code,
            screen_width=screen_size[0],
            screen_height=screen_size[1],
            coordinate_type=coordinate_type,
            coordinate_normalizer=coordinate_normalizer,
        )

        if ("code" not in sections or sections["code"] is None or sections["code"] == "") or (
            "action" not in sections or sections["action"] is None or sections["action"] == ""
        ):
            logger.error("Missing required action or code section")
            return _parser_error_result(
                f"<Error>: no code parsed: {input_string}",
                sections,
            )

        return sections["action"], [sections["code"]], sections

    except Exception as e:
        error_message = (
            f"<Error>: parsing response: {str(e)}\nTraceback:\n{traceback.format_exc()}\nInput string: {input_string}"
        )
        logger.exception(error_message)
        return _parser_error_result(error_message, sections)


def _parse_response_to_cot_and_action_new(
    response,
    screen_size,
    coordinate_type,
    thinking: bool,
    coordinate_normalizer: str = "new",
) -> tuple[str, list[str], dict]:
    """Parse response including Thought (via <think> tags or ## Thought), Action and code block"""
    logger.warning(f"Response: {response}")
    input_string = response["content"].lstrip()

    sections = {}
    try:
        if thinking:
            if "reasoning_content" in response:
                sections["thought"] = response["reasoning_content"].strip()
            else:
                sections["thought"] = response.get("reasoning", "").strip()
            logger.info(f"Extracted thought (thinking): {sections['thought']}")
            m = re.search(r"^##\s*Action\b", input_string, flags=re.MULTILINE)
            if m:
                input_string = input_string[m.start() :]
        else:
            thought = re.search(
                r"^##\s*Thought\s*:?[\n\r]+(.*?)(?=^##\s*Action:|^##|\Z)",
                input_string,
                re.DOTALL | re.MULTILINE,
            )
            if thought:
                sections["thought"] = thought.group(1).strip()
            else:
                sections["thought"] = ""

            logger.info(f"Extracted thought (non-thinking): {sections['thought']}")

        xml_result = _xml_tool_call_to_code(input_string)
        if xml_result is not None:
            low_level_instruction, pyautogui_actions, xml_sections = xml_result
            sections.update(xml_sections)
            if sections.get("code") in {"WAIT", "DONE", "FAIL"}:
                return low_level_instruction, pyautogui_actions, sections
            if _uses_pyautogui_alias_or_from_import(sections["code"]):
                return _parser_error_result(
                    "<Error>: pyautogui aliases and from-imports are not supported",
                    sections,
                )
            projected = _project_coordinates(
                sections["code"],
                screen_width=screen_size[0],
                screen_height=screen_size[1],
                coordinate_type=coordinate_type,
                coordinate_normalizer=coordinate_normalizer,
            )
            sections["code"] = projected
            return low_level_instruction, [projected], sections

        action = _legacy_action_section(input_string)
        if action:
            sections["action"] = action

        code_blocks = re.findall(
            r"```(?:code|python)?\s*(.*?)\s*```",
            input_string,
            re.DOTALL | re.IGNORECASE,
        )
        if not code_blocks:
            loose_result = _loose_toolish_response_to_code(input_string)
            if loose_result is not None:
                low_level_instruction, pyautogui_actions, loose_sections = loose_result
                sections.update(loose_sections)
                if sections.get("code") in {"WAIT", "DONE", "FAIL"}:
                    return low_level_instruction, pyautogui_actions, sections
                if _uses_pyautogui_alias_or_from_import(sections["code"]):
                    return _parser_error_result(
                        "<Error>: pyautogui aliases and from-imports are not supported",
                        sections,
                    )
                projected = _project_coordinates(
                    sections["code"],
                    screen_width=screen_size[0],
                    screen_height=screen_size[1],
                    coordinate_type=coordinate_type,
                    coordinate_normalizer=coordinate_normalizer,
                )
                sections["code"] = projected
                return low_level_instruction, [projected], sections
            logger.error("No code blocks found in the input string")
            return _parser_error_result(
                f"<Error>: no code blocks found in the input string: {input_string}",
                sections,
            )

        code_block = code_blocks[-1].strip()
        sections["original_code"] = code_block

        if "computer.wait" in code_block.lower():
            sections["code"] = "WAIT"
            return sections.get("action", "Wait."), ["WAIT"], sections
        elif "computer.terminate" in code_block.lower():
            lower_block = code_block.lower()
            if ("failure" in lower_block) or ("fail" in lower_block):
                sections["code"] = "FAIL"
                sections["status"] = "failure"
                sections["termination_source"] = "model_explicit"
                return code_block, ["FAIL"], sections
            elif "success" in lower_block:
                sections["code"] = "DONE"
                sections["status"] = "success"
                sections["termination_source"] = "model_explicit"
                return code_block, ["DONE"], sections
            else:
                logger.error("Terminate action found but no specific status provided in code block")
                return _parser_error_result(
                    f"<Error>: terminate action found but no specific status provided in code block: {input_string}",
                    sections,
                )

        corrected_code = code_block
        sections["code"] = corrected_code
        if _uses_pyautogui_alias_or_from_import(corrected_code):
            return _parser_error_result(
                "<Error>: pyautogui aliases and from-imports are not supported",
                sections,
            )
        sections["code"] = _project_coordinates(
            corrected_code,
            screen_width=screen_size[0],
            screen_height=screen_size[1],
            coordinate_type=coordinate_type,
            coordinate_normalizer=coordinate_normalizer,
        )

        if ("code" not in sections or sections["code"] is None or sections["code"] == "") or (
            "action" not in sections or sections["action"] is None or sections["action"] == ""
        ):
            logger.error("Missing required action or code section")
            return _parser_error_result(
                f"<Error>: no code parsed: {input_string}",
                sections,
            )

        return sections["action"], [sections["code"]], sections

    except Exception as e:
        error_message = (
            f"<Error>: parsing response: {str(e)}\nTraceback:\n{traceback.format_exc()}\nInput string: {input_string}"
        )
        logger.exception(error_message)
        return _parser_error_result(error_message, sections)


def _should_fallback_to_legacy_parser(
    low_level_instruction: str,
    pyautogui_actions: list[str],
) -> bool:
    return "<Error>" in low_level_instruction and (not pyautogui_actions or pyautogui_actions == ["FAIL"])


def parse_response_to_cot_and_action(
    response,
    screen_size,
    coordinate_type,
    thinking: bool,
    parser_mode: str = "",
    coordinate_normalizer: str = "",
    prompt_mode: str = "legacy",
) -> tuple[str, list[str], dict]:
    """Parse response including Thought (via <think> tags or ## Thought), Action and code block"""
    response = _normalize_provider_reasoning_response(response)
    if coordinate_normalizer == "":
        coordinate_normalizer = "legacy" if parser_mode == "legacy" else "new"

    if parser_mode == "legacy":
        return _parse_response_to_cot_and_action_legacy(
            response,
            screen_size,
            coordinate_type,
            thinking=thinking,
            coordinate_normalizer=coordinate_normalizer,
        )

    new_result = _parse_response_to_cot_and_action_new(
        response,
        screen_size,
        coordinate_type,
        thinking=thinking,
        coordinate_normalizer=coordinate_normalizer,
    )
    if parser_mode != "new_with_legacy_fallback" or prompt_mode != "legacy":
        return new_result

    low_level_instruction, pyautogui_actions, sections = new_result
    if not _should_fallback_to_legacy_parser(
        low_level_instruction,
        pyautogui_actions,
    ):
        return new_result

    legacy_result = _parse_response_to_cot_and_action_legacy(
        response,
        screen_size,
        coordinate_type,
        thinking=thinking,
        coordinate_normalizer=coordinate_normalizer,
    )
    legacy_low_level_instruction, legacy_pyautogui_actions, legacy_sections = legacy_result
    if _should_fallback_to_legacy_parser(
        legacy_low_level_instruction,
        legacy_pyautogui_actions,
    ):
        return new_result

    legacy_sections["parser_fallback"] = "legacy"
    legacy_sections["parser_primary_error"] = low_level_instruction
    return legacy_result


def project_coordinate_to_absolute_scale_legacy(
    pyautogui_code_relative_coordinates,
    screen_width,
    screen_height,
    coordinate_type="relative",
):
    """
    Convert the relative coordinates in the pyautogui code to absolute coordinates based on the logical screen size.
    """

    def _coordinate_projection(x, y, screen_width, screen_height, coordinate_type):
        if x <= 1.0 and y <= 1.0:
            return int(round(x * screen_width)), int(round(y * screen_height))
        else:
            return int(round(x)), int(round(y))

    pattern = r"(pyautogui\.\w+\([^\)]*\))"
    matches = re.findall(pattern, pyautogui_code_relative_coordinates)

    new_code = pyautogui_code_relative_coordinates

    for full_call in matches:
        func_name_pattern = r"(pyautogui\.\w+)\((.*)\)"
        func_match = re.match(func_name_pattern, full_call, re.DOTALL)
        if not func_match:
            continue

        func_name = func_match.group(1)
        args_str = func_match.group(2)

        try:
            parsed = ast.parse(f"func({args_str})").body[0].value
            parsed_args = parsed.args
            parsed_keywords = parsed.keywords

        except SyntaxError:
            return pyautogui_code_relative_coordinates

        function_parameters = {
            "click": ["x", "y", "clicks", "interval", "button", "duration", "pause"],
            "rightClick": ["x", "y", "duration", "tween", "pause"],
            "middleClick": ["x", "y", "duration", "tween", "pause"],
            "doubleClick": ["x", "y", "interval", "button", "duration", "pause"],
            "tripleClick": ["x", "y", "interval", "button", "duration", "pause"],
            "moveTo": ["x", "y", "duration", "tween", "pause"],
            "dragTo": ["x", "y", "duration", "button", "mouseDownUp", "pause"],
        }

        func_base_name = func_name.split(".")[-1]

        param_names = function_parameters.get(func_base_name, [])

        args = {}
        for idx, arg in enumerate(parsed_args):
            if idx < len(param_names):
                param_name = param_names[idx]
                arg_value = ast.literal_eval(arg)
                args[param_name] = arg_value

        try:
            for kw in parsed_keywords:
                param_name = kw.arg
                arg_value = ast.literal_eval(kw.value)
                args[param_name] = arg_value
        except Exception as e:
            logger.error(f"Error parsing keyword arguments: {e}")
            return pyautogui_code_relative_coordinates

        updated = False
        if "x" in args and "y" in args:
            try:
                x_rel = float(args["x"])
                y_rel = float(args["y"])
                x_abs, y_abs = _coordinate_projection(x_rel, y_rel, screen_width, screen_height, coordinate_type)
                args["x"] = x_abs
                args["y"] = y_abs
                updated = True
            except ValueError:
                pass

        if updated:
            reconstructed_args = []
            for idx, param_name in enumerate(param_names):
                if param_name in args:
                    arg_value = args[param_name]
                    if isinstance(arg_value, str):
                        arg_repr = f"'{arg_value}'"
                    else:
                        arg_repr = str(arg_value)
                    reconstructed_args.append(arg_repr)
                else:
                    break

            used_params = set(param_names[: len(reconstructed_args)])
            for kw in parsed_keywords:
                if kw.arg not in used_params:
                    arg_value = args[kw.arg]
                    if isinstance(arg_value, str):
                        arg_repr = f"{kw.arg}='{arg_value}'"
                    else:
                        arg_repr = f"{kw.arg}={arg_value}"
                    reconstructed_args.append(arg_repr)

            new_args_str = ", ".join(reconstructed_args)
            new_full_call = f"{func_name}({new_args_str})"
            new_code = new_code.replace(full_call, new_full_call)

    return new_code


def project_coordinate_to_absolute_scale(
    pyautogui_code_relative_coordinates,
    screen_width,
    screen_height,
    coordinate_type="relative",
):
    """
    Convert the relative coordinates in the pyautogui code to absolute coordinates based on the logical screen size.
    """

    def _coordinate_projection(x, y, screen_width, screen_height, coordinate_type):
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            projected_x = int(round(x * (screen_width - 1)))
            projected_y = int(round(y * (screen_height - 1)))
        else:
            projected_x = int(round(x))
            projected_y = int(round(y))
        return projected_x, projected_y

    pattern = r"(pyautogui\.\w+\([^\)]*\))"
    matches = re.findall(pattern, pyautogui_code_relative_coordinates)

    new_code = pyautogui_code_relative_coordinates

    for full_call in matches:
        func_name_pattern = r"(pyautogui\.\w+)\((.*)\)"
        func_match = re.match(func_name_pattern, full_call, re.DOTALL)
        if not func_match:
            continue

        func_name = func_match.group(1)
        args_str = func_match.group(2)

        try:
            parsed = ast.parse(f"func({args_str})").body[0].value
            parsed_args = parsed.args
            parsed_keywords = parsed.keywords

        except SyntaxError:
            return pyautogui_code_relative_coordinates

        function_parameters = {
            "click": ["x", "y", "clicks", "interval", "button", "duration", "pause"],
            "rightClick": ["x", "y", "duration", "tween", "pause"],
            "middleClick": ["x", "y", "duration", "tween", "pause"],
            "doubleClick": ["x", "y", "interval", "button", "duration", "pause"],
            "tripleClick": ["x", "y", "interval", "button", "duration", "pause"],
            "moveTo": ["x", "y", "duration", "tween", "pause"],
            "dragTo": ["x", "y", "duration", "button", "mouseDownUp", "pause"],
            "mouseDown": ["x", "y", "button", "duration", "tween", "pause"],
            "mouseUp": ["x", "y", "button", "duration", "tween", "pause"],
            "scroll": ["clicks", "x", "y", "pause"],
            "hscroll": ["clicks", "x", "y", "pause"],
            "vscroll": ["clicks", "x", "y", "pause"],
        }

        func_base_name = func_name.split(".")[-1]

        param_names = function_parameters.get(func_base_name, [])

        args = {}
        for idx, arg in enumerate(parsed_args):
            if idx < len(param_names):
                param_name = param_names[idx]
                arg_value = ast.literal_eval(arg)
                args[param_name] = arg_value

        try:
            for kw in parsed_keywords:
                param_name = kw.arg
                arg_value = ast.literal_eval(kw.value)
                args[param_name] = arg_value
        except Exception as e:
            logger.error(f"Error parsing keyword arguments: {e}")
            return pyautogui_code_relative_coordinates

        updated = False
        if "x" in args and "y" in args:
            try:
                x_rel = float(args["x"])
                y_rel = float(args["y"])
                x_abs, y_abs = _coordinate_projection(x_rel, y_rel, screen_width, screen_height, coordinate_type)
                args["x"] = x_abs
                args["y"] = y_abs
                updated = True
            except ValueError:
                pass

        if updated:
            reconstructed_args = []
            for idx, param_name in enumerate(param_names):
                if param_name in args:
                    arg_value = args[param_name]
                    if isinstance(arg_value, str):
                        arg_repr = f"'{arg_value}'"
                    else:
                        arg_repr = str(arg_value)
                    reconstructed_args.append(arg_repr)
                else:
                    break

            used_params = set(param_names[: len(reconstructed_args)])
            for kw in parsed_keywords:
                if kw.arg not in used_params:
                    arg_value = args[kw.arg]
                    if isinstance(arg_value, str):
                        arg_repr = f"{kw.arg}='{arg_value}'"
                    else:
                        arg_repr = f"{kw.arg}={arg_value}"
                    reconstructed_args.append(arg_repr)

            new_args_str = ", ".join(reconstructed_args)
            new_full_call = f"{func_name}({new_args_str})"
            new_code = new_code.replace(full_call, new_full_call)

    return new_code


def transform_action_to_code_block(action):
    if any(
        keyword in action
        for keyword in [
            "computer.terminate",
            "computer.wait",
            "browser.select_option",
            "browser.clear",
        ]
    ):
        return f"```code\n{action}\n```"
    else:
        return f"```python\n{action}\n```"
