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

"""Conservative answer-format recovery for auxiliary normalized accuracy."""

import json
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


GRADER_PATH = Path(__file__).resolve().parents[3] / "resources_servers/frontiermath/grading.py"
RECOVERABLE_STATUSES = {"missing_answer", "invalid_expression"}


@dataclass(frozen=True)
class NormalizedGrade:
    reward: float
    recovered_answer: str | None = None
    recovery_method: str | None = None
    failure_reason: str | None = None


class NormalizationVerifierError(RuntimeError):
    """An auxiliary verification attempt failed without producing a valid grade."""


def _response_text(row: dict) -> str:
    """Return visible assistant text from a serialized Responses API response."""
    response = row.get("response") or {}
    chunks = []
    for item in response.get("output") or []:
        if item.get("type") != "message":
            continue
        for content in item.get("content") or []:
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                chunks.append(content["text"])
    return "".join(chunks)


def _last_complete_box(text: str) -> str | None:
    """Find the last complete box outside hidden reasoning tags."""
    text = re.sub(r"<(think|thinking)>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.split(r"<(?:think|thinking)>", text, maxsplit=1, flags=re.IGNORECASE)[0]
    answers = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        depth = 1
        for index in range(match.end(), len(text)):
            depth += (text[index] == "{") - (text[index] == "}")
            if depth == 0:
                answer = text[match.end() : index].strip()
                if answer:
                    answers.append(answer)
                break
    return answers[-1] if answers else None


def _top_level_rhs(text: str) -> str | None:
    """Recover only a single-letter answer assignment, never solve an equation."""
    assignment = re.fullmatch(r"\s*[A-Za-z]\s*=\s*([^=<>]+)", text)
    if assignment is None:
        return None
    return assignment[1].strip() or None


def _normalize_latex_format(text: str) -> str:
    """Remove presentation-only LaTeX that commonly prevents exact parsing."""
    normalized = re.sub(r"\\(?:dfrac|tfrac)\b", r"\\frac", text)
    normalized = re.sub(r"\\(?:displaystyle|left|right|Biggl|Biggr|biggl|biggr|Bigl|Bigr|bigl|bigr)\b", "", normalized)
    normalized = re.sub(r"\\[,;!:]", "", normalized)
    return re.sub(r"\s+", "", normalized)


def recovery_candidates(row: dict) -> Iterator[tuple[str, str]]:
    """Yield gold-independent formatting recoveries in deterministic order."""
    extracted = row.get("extracted_answer")
    complete_box = _last_complete_box(_response_text(row))
    bases = []
    if complete_box:
        bases.append(("last_complete_box", complete_box))
    if isinstance(extracted, str) and extracted.strip():
        rhs = _top_level_rhs(extracted)
        if rhs:
            bases.append(("top_level_rhs", rhs))
        bases.append(("latex_format", extracted))

    seen = {extracted} if isinstance(extracted, str) else set()
    for method, candidate in bases:
        variants = [(method, candidate)]
        formatted = _normalize_latex_format(candidate)
        if formatted != candidate:
            formatted_method = "latex_format" if method == "latex_format" else f"{method}+latex_format"
            variants.append((formatted_method, formatted))
        for variant_method, variant in variants:
            if variant and variant not in seen:
                seen.add(variant)
                yield variant_method, variant


def _grade_candidate(row: dict, candidate: str) -> bool:
    """Run the exact verifier in a bounded subprocess."""
    candidate = unicodedata.normalize("NFKC", candidate).replace("−", "-")
    candidate = "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in candidate)
    if row["answer_type"] == "integer" and re.fullmatch(r"[+-]?\d+", candidate):
        return int(candidate) == int(row["expected_answer"])
    request = {
        "expected_answer": row["expected_answer"],
        "answer_type": row["answer_type"],
        "generated_answer": rf"\boxed{{{candidate}}}",
    }
    try:
        process = subprocess.run(
            [sys.executable, str(GRADER_PATH)],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            timeout=5,
            check=False,
        )
        if process.returncode:
            raise NormalizationVerifierError(f"Normalization verifier exited with code {process.returncode}")
        result = json.loads(process.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        raise NormalizationVerifierError("Normalization verifier could not run or returned invalid output") from None
    if (
        not isinstance(result, dict)
        or result.get("reward") not in (0.0, 1.0)
        or result.get("grading_status")
        not in {"correct", "incorrect", "missing_answer", "invalid_expression", "answer_too_long"}
    ):
        raise NormalizationVerifierError("Normalization verifier returned an invalid grade")
    return result.get("reward") == 1.0


def normalized_grade(row: dict) -> NormalizedGrade:
    """Keep strict credit and recover only exact answers rejected for formatting."""
    strict_reward = float(row["reward"])
    if strict_reward == 1.0 or row["grading_status"] not in RECOVERABLE_STATUSES:
        return NormalizedGrade(strict_reward)
    try:
        for method, candidate in recovery_candidates(row):
            if _grade_candidate(row, candidate):
                return NormalizedGrade(1.0, candidate, method)
    except NormalizationVerifierError as exc:
        return NormalizedGrade(strict_reward, failure_reason=str(exc))
    return NormalizedGrade(0.0)
