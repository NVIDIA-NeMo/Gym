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
"""Compose optional answer-judging instructions around the measured v11 guidelines."""

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints

from nemo_gym.core import NeMoGymResponse


VerdictMode = Literal["binary", "yes_no_unresolved"]
VerdictFormat = Literal["line", "json"]
GuidelineScope = Literal["stem", "cross_domain"]
type AnswerRuleList = list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]]

_CROSS_DOMAIN = """The question may come from any subject. The named subjects and examples illustrate ways to
evaluate equivalence. Apply only rules relevant to what this question asks. Preserve distinctions
that change the answer, including a mathematical restriction or a legal exception."""
_ABSTENTION = """If the supplied evidence cannot settle correctness, including a material conflict between the
question and reference, choose unresolved even if the candidate repeats the reference."""
_THREE_WAY_LINE = """An answer that is demonstrably wrong earns no.
End with exactly one line: Judgement: 'yes', Judgement: 'no', or Judgement: 'unresolved'."""


def answer_template(
    template: str, *, scope: GuidelineScope, verdict_mode: VerdictMode, verdict_format: VerdictFormat = "line"
) -> str:
    """Keep the default template verbatim and reuse its rule block in opt-in modes."""
    if scope == "stem" and verdict_mode == "binary" and verdict_format == "line":
        return template
    context, sep, body = template.partition("# GUIDELINES #")
    guidelines, close, footer = body.partition("<important>")
    instructions, fields, inputs = footer.partition("**Question**:")
    if not (sep and close and fields):
        raise ValueError("answer guideline and verdict options require the stem_v11 template sections")
    if scope == "cross_domain":
        context = _CROSS_DOMAIN
    if verdict_format == "json":
        labels = '"correct" or "incorrect"'
        if verdict_mode == "yes_no_unresolved":
            labels = '"correct", "incorrect", or "unresolved"'
        instructions = (
            "Return exactly one JSON object with three string fields and no surrounding prose or Markdown. "
            f'Set "verdict" to {labels}. Set "reason_code" to a short machine-readable reason and '
            '"evidence" to a brief, specific justification grounded in the question, reference, and student solution.'
        )
        if verdict_mode == "yes_no_unresolved":
            instructions = (
                "First decide whether the question and reference supply enough information to justify a grade. "
                "If a necessary condition is missing or they materially conflict, return unresolved. "
                "This check takes precedence over the exact-match rule even when the candidate repeats the reference.\n"
                + instructions
            )
    elif verdict_mode == "yes_no_unresolved":
        instructions = _ABSTENTION + " " + _THREE_WAY_LINE
    else:
        _, close, instructions = instructions.partition("</important>")
        if not close:
            raise ValueError("stem_v11 is missing the end of its guidance section")
    return "\n\n".join((context.strip(), sep, guidelines.strip(), instructions.strip(), fields + inputs))


def add_answer_rules(template: str, rules: AnswerRuleList) -> str:
    """Append the environment's additional answer requirements."""
    if not rules:
        return template
    before, closing_tag, after = template.rpartition("</rule>")
    if not closing_tag:
        raise ValueError("extra_answer_rules requires an answer template with a </rule> marker")
    precedence = "Apply the additional rules below even for an exact reference match. They take precedence over the built-in guidelines."
    blocks = "\n\n" + precedence + "".join(f"\n\n<rule>\n{rule}\n</rule>" for rule in rules)
    # Only the template's own placeholders should be expanded when rendering the row.
    return before + closing_tag + blocks.replace("{", "{{").replace("}", "}}") + after


def final_verdict(text: str) -> str | None:
    """Only the closing verdict line can decide a three-way judgment."""
    final = text.rsplit("</think>", 1)[-1].strip().splitlines()
    if not final:
        return None
    match = re.fullmatch(r"""Judgement:\s*(['"]?)(yes|no|unresolved)\1\.?""", final[-1].strip(), re.IGNORECASE)
    return match[2].lower() if match else None


class JsonJudgment(BaseModel, extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1):
    """The model's verdict and supporting evidence for one answer comparison."""

    verdict: Literal["correct", "incorrect", "unresolved"]
    reason_code: str
    evidence: str

    @property
    def label(self) -> str:
        return {"correct": "yes", "incorrect": "no", "unresolved": "unresolved"}[self.verdict]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def _block_text(block) -> str | None:
    if isinstance(block, dict) and block.get("type") == "input_text":
        return block.get("text")
    if getattr(block, "type", None) == "output_text":
        return block.text
    return None


def policy_text(response: NeMoGymResponse) -> str:
    """Read the last assistant message, even if provider bookkeeping follows it."""
    for item in reversed(response.output):
        if item.type == "message" and item.role == "assistant":
            if isinstance(item.content, str):
                return item.content
            return "\n".join(text for block in item.content if (text := _block_text(block)) is not None)
    return ""


def judge_text(response: NeMoGymResponse, *, join_blocks: bool = False, allow_partial: bool = False) -> str | None:
    """Read the closing judge message. Binary and rubric parsers use its closing text block."""
    items = [item for item in response.output if item.type != "compaction"]
    if not items:
        return None
    *prefix, final = items
    if final.type != "message" or final.role != "assistant":
        return None
    if not allow_partial:
        if response.error or response.status not in (None, "completed") or response.incomplete_details is not None:
            return None
        if getattr(final, "phase", None) == "commentary" or getattr(final, "status", "completed") != "completed":
            return None
    if join_blocks and any(
        (item.type == "message" and (item.role != "assistant" or getattr(item, "phase", None) != "commentary"))
        or (item.type != "message" and getattr(item, "status", None) not in (None, "completed"))
        for item in prefix
    ):
        return None
    if isinstance(final.content, str):
        return final.content
    parts = []
    for block in final.content:
        text = _block_text(block)
        if text is None:
            return None
        parts.append(text)
    return ("".join(parts) if join_blocks else parts[-1]) if parts else None


def parse_json_judgment(text: str | None, *, verdict_mode: VerdictMode) -> JsonJudgment | None:
    if not text:
        return None
    try:
        judgment = JsonJudgment.model_validate(json.loads(text, object_pairs_hook=_unique_fields))
    except (ValueError, RecursionError):
        return None
    if verdict_mode == "binary" and judgment.verdict == "unresolved":
        return None
    return judgment
