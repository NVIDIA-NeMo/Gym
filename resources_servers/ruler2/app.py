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
"""RULER v2 (ruler2) resources server.

Implements the scoring logic for RULER v2 — a 12-task long-context benchmark
suite spanning needle-in-haystack (NIAH), MMLU-with-distractors, and
HotpotQA-with-distractors variants. Ports the verifier from
https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/evaluation/evaluator/ruler.py
(``eval_ruler2``) and the multichoice route from
``nemo_skills/evaluation/evaluator/mcq.py``, plus an opt-in strict exact route
(``eval_type=ruler2_exact``) for stress extension tasks.

Routing
-------
A single server handles three evaluator types, dispatched by per-row
``eval_type`` metadata (unknown ``eval_type`` or mismatched
``(task, eval_type, match_type)`` tuples fail closed with ``ValueError``):

- ``eval_type=ruler2``: soft string-match score in [0, 1] using
  ``max(substring_match, 1 - WER)`` aggregated by ``match_type``.
  - ``match_type=all``: average across reference list.
  - ``match_type=part``: max across reference list, after stripping
    ``Document N:`` document-prefix headers.
  - ``match_type=2steps``: same as ``all`` but only on the last
    paragraph (``preds.split("\\n\\n")[-1]``).
- ``eval_type=multichoice``: exact-match against a single-letter answer
  extracted from ``\\boxed{}`` (with relaxed regex fallback). Reward is
  1.0 / 0.0.
- ``eval_type=ruler2_exact``: strict single-answer exact verifier
  (``match_type=exact_single``) for opt-in stress extensions. Requires one
  anchored final-answer field and rejects negation, hedging, competing
  answer-shaped values, and buried abstentions.

All routes normalize the prediction by replacing ASCII control
characters ``[\\x00-\\x1f]`` with newlines and stripping (matching
``eval_ruler2.default_parse``).
"""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional

import editdistance
from pydantic import Field


try:
    from metrics_ext import (
        compute_effective_length,
        compute_fail_loud_harmonic_mean,
        compute_paired_arm_metrics,
        score_exact_single,
        wilson_ci95,
        wilson_ci95_from_binary_rewards,
    )
except ImportError:
    from resources_servers.ruler2.metrics_ext import (
        compute_effective_length,
        compute_fail_loud_harmonic_mean,
        compute_paired_arm_metrics,
        score_exact_single,
        wilson_ci95,
        wilson_ci95_from_binary_rewards,
    )

from nemo_gym.metrics import (
    compute_pass_majority_metrics,
    compute_subset_metrics,
    highest_k_metrics,
)
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


_NON_PRINTABLE_RE = re.compile(r"[\x00-\x1f]")
_DOCUMENT_HEADER_RE = re.compile(r"Document \d+:(?:.*\n)+?\n")

# The 12 canonical ruler2 sub-tasks — used to compute the across-suite
# mean (Tier 3) only when the suite is fully present in a run.
RULER2_SUBTASKS: tuple[str, ...] = (
    "mk_niah_basic",
    "mk_niah_easy",
    "mk_niah_medium",
    "mk_niah_hard",
    "mv_niah_basic",
    "mv_niah_easy",
    "mv_niah_medium",
    "mv_niah_hard",
    "qa_basic",
    "qa_easy",
    "qa_medium",
    "qa_hard",
)

# Opt-in stress-extension sub-tasks (strictly excluded from canonical ruler2_suite_avg).
RULER2_EXTENSION_SUBTASKS: tuple[str, ...] = (
    "perturbation_niah_v1",
    "temporal_retraction_v1",
    "abstention_qa_v1",
    "multihop_chain_v1",
)

# Correlated paired extension tasks (share pair_id/haystack; report arm rates + paired_delta, never pooled Wilson CI).
RULER2_PAIRED_EXTENSION_SUBTASKS: tuple[str, ...] = (
    "perturbation_niah_v1",
    "abstention_qa_v1",
)

# Independent binary extension tasks eligible for 95% Wilson score CIs (approximate binomial interval).
RULER2_INDEPENDENT_EXTENSION_SUBTASKS: tuple[str, ...] = (
    "temporal_retraction_v1",
    "multihop_chain_v1",
)

_CANONICAL_TASK_ROUTING: dict[str, tuple[str, str | None]] = {
    "mk_niah_basic": ("ruler2", "all"),
    "mk_niah_easy": ("ruler2", "all"),
    "mk_niah_medium": ("multichoice", None),
    "mk_niah_hard": ("multichoice", None),
    "mv_niah_basic": ("ruler2", "all"),
    "mv_niah_easy": ("ruler2", "all"),
    "mv_niah_medium": ("ruler2", "2steps"),
    "mv_niah_hard": ("ruler2", "all"),
    "qa_basic": ("ruler2", "part"),
    "qa_easy": ("ruler2", "part"),
    "qa_medium": ("ruler2", "part"),
    "qa_hard": ("ruler2", "part"),
}

_SUPPORTED_EVAL_TYPES: tuple[str, ...] = ("multichoice", "ruler2", "ruler2_exact")

__all__ = [
    "RULER2_SUBTASKS",
    "RULER2_EXTENSION_SUBTASKS",
    "RULER2_PAIRED_EXTENSION_SUBTASKS",
    "RULER2_INDEPENDENT_EXTENSION_SUBTASKS",
    "Ruler2ResourcesServer",
    "Ruler2ResourcesServerConfig",
    "Ruler2RunRequest",
    "Ruler2VerifyRequest",
    "Ruler2VerifyResponse",
    "_default_parse",
    "_soft_match",
    "_wer",
    "compute_effective_length",
    "compute_fail_loud_harmonic_mean",
    "compute_paired_arm_metrics",
    "extract_mcq_letter",
    "score_exact_single",
    "string_match_2steps_single",
    "string_match_all_single",
    "string_match_part_single",
    "wilson_ci95",
    "wilson_ci95_from_binary_rewards",
]


class Ruler2ResourcesServerConfig(BaseResourcesServerConfig):
    # Opt-in switch to also emit canonical ruler2_suite_harmonic/* diagnostic keys.
    # Kept False by default so canonical-only compute_metrics() output keys remain unchanged.
    enable_suite_diagnostics: bool = False


class Ruler2RunRequest(BaseRunRequest):
    # ``expected_answer`` is the list of reference strings the soft string
    # match aggregates over (ruler2 path), a single uppercase letter
    # (multichoice path), or a single gold answer string (ruler2_exact path).
    # For ruler2, the field is always a list of strings by construction in
    # prepare.py (even single-answer tasks wrap the answer in a one-element list).
    expected_answer: Any
    eval_type: str = "ruler2"
    match_type: str = "all"
    # Per-row metadata used for cross-route validation and stratified metric reporting.
    task: Optional[str] = None
    length: Optional[int] = None
    # Optional paired-extension fields (omitted from serialization when None).
    pair_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    perturbation_kind: str | None = Field(default=None, exclude_if=lambda value: value is None)
    answerable: bool | None = Field(default=None, exclude_if=lambda value: value is None)


class Ruler2VerifyRequest(Ruler2RunRequest, BaseVerifyRequest):
    pass


class Ruler2VerifyResponse(BaseVerifyResponse):
    eval_type: str
    match_type: str
    task: Optional[str] = None
    length: Optional[int] = None
    predicted_answer: Optional[str]
    extracted_answer: Optional[str]
    exact_rejection_reason: str | None = Field(default=None, exclude_if=lambda value: value is None)
    pair_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    perturbation_kind: str | None = Field(default=None, exclude_if=lambda value: value is None)
    answerable: bool | None = Field(default=None, exclude_if=lambda value: value is None)


def _default_parse(prediction: str) -> str:
    """Mirror ``eval_ruler2.default_parse``: strip non-printable controls."""
    prediction = prediction.strip()
    return _NON_PRINTABLE_RE.sub("\n", prediction).strip()


def _wer(hypothesis: str, reference: str) -> float:
    """Word error rate between two strings, single-pair form.

    Returns ``+inf`` when reference has zero words (matches the Skills
    implementation, which would also yield inf in that branch).
    """
    h_list = hypothesis.split()
    r_list = reference.split()
    if not r_list:
        return float("inf")
    return editdistance.eval(h_list, r_list) / len(r_list)


def _soft_match(pred: str, ref: str) -> float:
    """``max(substring, 1 - WER)`` with both sides lowercased.

    This is the inner scoring kernel shared across all three match types.
    """
    p = pred.lower()
    r = ref.lower()
    substring_score = 1.0 if r in p else 0.0
    return max(substring_score, 1.0 - _wer(p, r))


def string_match_all_single(preds: str, refs: List[str]) -> float:
    """Average soft-match across all references."""
    if not refs:
        return 0.0
    return sum(_soft_match(preds, r) for r in refs) / len(refs)


def string_match_part_single(preds: str, refs: List[str]) -> float:
    """Max soft-match across references after stripping Document N: headers."""
    preds = _DOCUMENT_HEADER_RE.sub("", preds)
    if not refs:
        return 0.0
    return max(_soft_match(preds, r) for r in refs)


def string_match_2steps_single(preds: str, refs: List[str]) -> float:
    """Average soft-match across references, computed on the last paragraph only."""
    preds = preds.split("\n\n")[-1]
    if not refs:
        return 0.0
    return sum(_soft_match(preds, r) for r in refs) / len(refs)


_MATCH_TYPE_FUNCS = {
    "all": string_match_all_single,
    "part": string_match_part_single,
    "2steps": string_match_2steps_single,
}


# Skills' search_boxed: locate the rightmost \boxed{...} and extract its
# contents. Implemented as a brace-balanced scan to handle nested braces.
def _search_boxed(string: str) -> Optional[str]:
    if "\\boxed" not in string:
        return None
    idx = string.rfind("\\boxed")
    if idx < 0:
        return None
    i = idx
    right_brace_idx = None
    open_braces = 0
    while i < len(string):
        if string[i] == "{":
            open_braces += 1
        elif string[i] == "}":
            open_braces -= 1
            if open_braces == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        return None
    retval = string[idx : right_brace_idx + 1]
    left = "\\boxed{"
    if not retval.startswith(left) or not retval.endswith("}"):
        return None
    return retval[len(left) : -1]


_REGEX_FINAL_ANSWER = re.compile(r"The final answer is (.+)$", re.MULTILINE)
_REGEX_LETTER_TAIL = re.compile(r"\b[A-Z]\b(?!.*\b[A-Z]\b)", re.DOTALL)
_REGEX_ANSWER_COLON = re.compile(r"(?i)[\*\_]{0,2}Answer[\*\_]{0,2}\s*:[\s\*\_]{0,2}\s*([A-Z])(?![a-zA-Z0-9])")


def _normalize_extracted_letter(s: str) -> str:
    """Mirror ``mcq.normalize_extracted_answer``: map non-Latin letter glyphs to A-D."""
    return (
        s.replace("أ", " A")
        .replace("ب", " B")
        .replace("ج", " C")
        .replace("د", " D")
        .replace("অ", " A")
        .replace("ব", " B")
        .replace("ড", " C")
        .replace("ঢ", " D")
        .replace("Ａ", " A")
        .replace("Ｂ", " B")
        .replace("Ｃ", " C")
        .replace("Ｄ", " D")
        .strip()
    )


def extract_mcq_letter(text: str) -> Optional[str]:
    """Port of ``eval_mcq.extract_letter`` with relaxed=True semantics.

    Tries ``The final answer is (.+)$`` regex first, then falls back to
    ``\\boxed{...}``, then to a tail-letter regex, then to an
    ``Answer:`` regex. Returns the parsed uppercase letter or None.
    """
    extracted: Optional[str] = None
    m = _REGEX_FINAL_ANSWER.findall(text)
    if m:
        extracted = m[-1]
    if extracted is None:
        extracted = _search_boxed(text)

    if extracted is not None:
        extracted = _normalize_extracted_letter(extracted)

    parsed_letter: Optional[str] = None
    if extracted is not None:
        if len(extracted) == 1:
            parsed_letter = extracted.upper()
        elif len(extracted) > 1:
            tail = _REGEX_LETTER_TAIL.findall(extracted)
            if tail:
                parsed_letter = tail[-1].strip().upper()

    if parsed_letter is None:
        m2 = _REGEX_ANSWER_COLON.findall(text)
        if m2:
            parsed_letter = m2[-1].strip().upper()

    return parsed_letter


def _validate_route_binding(task: str | None, eval_type: str, match_type: str) -> None:
    """Fail closed on unknown eval_type or mismatched (task, eval_type, match_type) tuples."""
    if eval_type not in _SUPPORTED_EVAL_TYPES:
        raise ValueError(f"Unsupported eval_type={eval_type!r}; expected one of {_SUPPORTED_EVAL_TYPES}")

    if eval_type == "ruler2_exact":
        if match_type != "exact_single":
            raise ValueError(
                f"Unsupported match_type={match_type!r} for eval_type='ruler2_exact'; expected 'exact_single'"
            )
        if task not in RULER2_EXTENSION_SUBTASKS:
            raise ValueError(
                f"eval_type='ruler2_exact' requires task in {RULER2_EXTENSION_SUBTASKS}; got task={task!r}"
            )
        return

    if task in RULER2_EXTENSION_SUBTASKS:
        raise ValueError(
            f"Extension task {task!r} cannot use eval_type={eval_type!r}; expected eval_type='ruler2_exact'"
        )
    if match_type == "exact_single":
        raise ValueError(f"match_type='exact_single' cannot be used with eval_type={eval_type!r}")
    if eval_type == "ruler2" and match_type not in _MATCH_TYPE_FUNCS:
        raise ValueError(
            f"Unsupported match_type={match_type!r} for eval_type='ruler2'; expected one of {sorted(_MATCH_TYPE_FUNCS)}"
        )

    if task in _CANONICAL_TASK_ROUTING:
        expected_eval_type, expected_match_type = _CANONICAL_TASK_ROUTING[task]
        if eval_type != expected_eval_type:
            raise ValueError(
                f"Canonical task {task!r} requires eval_type={expected_eval_type!r}; got eval_type={eval_type!r}"
            )
        if expected_match_type is not None and match_type != expected_match_type:
            raise ValueError(
                f"Canonical task {task!r} requires match_type={expected_match_type!r}; got match_type={match_type!r}"
            )


def _is_unverified_failed_zero_rollout(r: Mapping[str, Any]) -> bool:
    """Return True only for an identifiable failed zero-reward rollout whose verifier never ran."""
    raw_reward = r.get("reward")
    if raw_reward is None or isinstance(raw_reward, bool):
        return False
    try:
        reward_val = float(raw_reward)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(reward_val) or reward_val != 0.0:
        return False
    if r.get("task") is not None or r.get("eval_type") is not None or r.get("match_type") is not None:
        return False
    return all(r.get(k) is None for k in ("predicted_answer", "extracted_answer", "exact_rejection_reason"))


def _validate_rollout_groups_for_metrics(
    tasks: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]], dict[str, list[list[dict[str, Any]]]]]:
    """Validate EVERY rollout row's (task, eval_type, match_type) and group consistency BEFORE aggregation."""
    canonical_groups: list[list[dict[str, Any]]] = []
    extension_groups: list[list[dict[str, Any]]] = []
    ext_by_task: dict[str, list[list[dict[str, Any]]]] = {}
    ext_set = set(RULER2_EXTENSION_SUBTASKS)

    for group_idx, rollouts in enumerate(tasks):
        if not rollouts:
            continue

        explicit_tasks = {str(r["task"]) for r in rollouts if r.get("task") is not None}
        if len(explicit_tasks) > 1:
            raise ValueError(f"Inconsistent task names within rollout group {group_idx}: {sorted(explicit_tasks)}")
        group_task = next(iter(explicit_tasks), None)

        explicit_eval_types = {str(r["eval_type"]) for r in rollouts if r.get("eval_type") is not None}
        if len(explicit_eval_types) > 1:
            raise ValueError(
                f"Inconsistent eval_type values within rollout group {group_idx}: {sorted(explicit_eval_types)}"
            )

        explicit_match_types = {str(r["match_type"]) for r in rollouts if r.get("match_type") is not None}
        if len(explicit_match_types) > 1:
            raise ValueError(
                f"Inconsistent match_type values within rollout group {group_idx}: {sorted(explicit_match_types)}"
            )

        is_extension_group = (
            (group_task in ext_set)
            or ("ruler2_exact" in explicit_eval_types)
            or ("exact_single" in explicit_match_types)
        )

        # Validate every individual rollout row's (task, eval_type, match_type) tuple before aggregation.
        # Missing-metadata fallback is restricted strictly to identifiable failed zero-reward rollouts.
        for r_idx, r in enumerate(rollouts):
            if is_extension_group:
                if _is_unverified_failed_zero_rollout(r) and group_task in ext_set:
                    continue
                raw_task = r.get("task")
                raw_eval = r.get("eval_type")
                raw_match = r.get("match_type")
                if raw_task is None:
                    raise ValueError(
                        f"Scored extension rollout at group {group_idx}, rollout {r_idx} is missing required explicit task."
                    )
                if raw_eval is None:
                    raise ValueError(
                        f"Extension task {str(raw_task)!r} at group {group_idx}, rollout {r_idx} requires explicit "
                        "eval_type='ruler2_exact'."
                    )
                if str(raw_eval) != "ruler2_exact":
                    _validate_route_binding(
                        str(raw_task), str(raw_eval), str(raw_match) if raw_match is not None else "all"
                    )
                if raw_match is None:
                    raise ValueError(
                        f"Scored extension rollout for {str(raw_task)!r} at group {group_idx}, rollout {r_idx} "
                        "requires explicit match_type='exact_single'."
                    )
                _validate_route_binding(str(raw_task), str(raw_eval), str(raw_match))
                continue

            if _is_unverified_failed_zero_rollout(r):
                continue

            row_task = str(r["task"]) if r.get("task") is not None else None
            raw_eval = r.get("eval_type")
            raw_match = r.get("match_type")

            if raw_eval is not None:
                eval_type = str(raw_eval)
                if raw_match is not None:
                    _validate_route_binding(row_task, eval_type, str(raw_match))
                else:
                    default_match = (
                        _CANONICAL_TASK_ROUTING[row_task][1] or "all" if row_task in _CANONICAL_TASK_ROUTING else "all"
                    )
                    _validate_route_binding(row_task, eval_type, default_match)
            elif raw_match is not None:
                match_type = str(raw_match)
                if row_task in _CANONICAL_TASK_ROUTING:
                    expected_eval, _ = _CANONICAL_TASK_ROUTING[row_task]
                    _validate_route_binding(row_task, expected_eval, match_type)
                elif match_type not in _MATCH_TYPE_FUNCS:
                    raise ValueError(
                        f"Unsupported match_type={match_type!r} at group {group_idx}, rollout {r_idx}; "
                        f"expected one of {sorted(_MATCH_TYPE_FUNCS)}"
                    )

        if group_task in _CANONICAL_TASK_ROUTING:
            canonical_groups.append(list(rollouts))
        elif group_task in ext_set:
            extension_groups.append(list(rollouts))
            ext_by_task.setdefault(group_task, []).append(list(rollouts))

    return canonical_groups, extension_groups, ext_by_task


class Ruler2ResourcesServer(SimpleResourcesServer):
    config: Ruler2ResourcesServerConfig

    async def verify(self, body: Ruler2VerifyRequest) -> Ruler2VerifyResponse:
        _validate_route_binding(body.task, body.eval_type, body.match_type)
        prediction = body.response.output_text
        predicted_answer = _default_parse(prediction)

        if body.eval_type == "multichoice":
            extracted = extract_mcq_letter(prediction)
            # ``expected_answer`` for multichoice is a single uppercase letter.
            gold = str(body.expected_answer).strip().upper() if body.expected_answer is not None else ""
            reward = 1.0 if (extracted is not None and extracted == gold) else 0.0
            return Ruler2VerifyResponse(
                **body.model_dump(),
                reward=reward,
                predicted_answer=predicted_answer,
                extracted_answer=extracted,
            )

        if body.eval_type == "ruler2_exact":
            if not isinstance(body.expected_answer, str) or not body.expected_answer.strip():
                raise ValueError(
                    "eval_type='ruler2_exact' requires a non-empty string expected_answer; "
                    f"got {type(body.expected_answer).__name__}"
                )
            reward, extracted, rejection_reason = score_exact_single(predicted_answer, body.expected_answer)
            return Ruler2VerifyResponse(
                **body.model_dump(),
                reward=float(reward),
                predicted_answer=predicted_answer,
                extracted_answer=extracted,
                exact_rejection_reason=rejection_reason,
            )

        # Default route: soft string match (eval_type=ruler2)
        match_fn = _MATCH_TYPE_FUNCS.get(body.match_type)
        if match_fn is None:
            raise ValueError(
                f"Unsupported match_type={body.match_type!r}; expected one of {sorted(_MATCH_TYPE_FUNCS)}"
            )
        # ``expected_answer`` is always a list of reference strings for the
        # ruler2 route.
        refs = body.expected_answer if isinstance(body.expected_answer, list) else [str(body.expected_answer)]
        refs = [str(r) for r in refs]
        reward = float(match_fn(prediction, refs))
        return Ruler2VerifyResponse(
            **body.model_dump(),
            reward=reward,
            predicted_answer=predicted_answer,
            extracted_answer=None,
        )

    @staticmethod
    def _score_fn(r: Dict[str, Any]) -> Dict[str, float]:
        return {"accuracy": float(r["reward"])}

    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Pass@k overall + per-sub-task breakdown + Tier-3 suite mean.

        The Tier-3 suite mean mirrors ``nemo_skills.dataset.ruler2.ruler2_score``:
        an arithmetic mean of per-sub-task accuracy emitted only when all 12
        canonical sub-tasks are present in the run (so partial-suite runs
        don't get a misleading headline number).

        Canonical-only runs emit the exact baseline key set by default. In mixed
        runs, overall ``pass@*`` spans all rows while suite aggregates enforce
        strict ``(task, eval_type)`` isolation:
        - ``ruler2_suite_avg/<rest>`` (and opt-in ``ruler2_suite_harmonic/<rest>``
          when ``config.enable_suite_diagnostics`` is enabled) aggregates only
          canonical tasks matching their canonical ``eval_type``.
        - ``ruler2_ext_avg/<rest>`` and ``ruler2_ext_harmonic/<rest>`` aggregate
          only ``eval_type="ruler2_exact"`` extension rows and require all 4
          ``RULER2_EXTENSION_SUBTASKS``.
        - Paired tasks (``perturbation_niah_v1``, ``abstention_qa_v1``) report
          arm-specific accuracy rates and pair-level ``paired_delta`` instead of
          a pooled binomial CI over correlated paired rows.
        - Independent binary extension tasks (``temporal_retraction_v1``,
          ``multihop_chain_v1``) emit 95% Wilson score CIs (approximate binomial
          interval) only for single-rollout binary ``{0, 1}`` rewards.
        """
        # Validate every rollout row's (task, eval_type, match_type) and group consistency BEFORE aggregation.
        canonical_groups, extension_groups, ext_by_task = _validate_rollout_groups_for_metrics(tasks)

        metrics, _, _, _ = compute_pass_majority_metrics(tasks, score_fn=self._score_fn)

        subset_metrics = compute_subset_metrics(tasks, subset_key="task", score_fn=self._score_fn)
        metrics.update(subset_metrics)

        # Group subset keys by metric-suffix (everything after "<task>/") so
        # we can emit a suite-mean for each (agg_mode, k, score_name) tuple
        # that's complete across all 12 sub-tasks.
        if canonical_groups:
            canonical_subset = (
                subset_metrics
                if len(canonical_groups) == len(tasks)
                else compute_subset_metrics(canonical_groups, subset_key="task", score_fn=self._score_fn)
            )
            canonical_suffix_to_values: Dict[str, Dict[str, float]] = {}
            for key, value in canonical_subset.items():
                if "/" not in key:
                    continue
                task_name, rest = key.split("/", 1)
                canonical_suffix_to_values.setdefault(rest, {})[task_name] = value

            for rest, by_task in canonical_suffix_to_values.items():
                if all(t in by_task for t in RULER2_SUBTASKS):
                    metrics[f"ruler2_suite_avg/{rest}"] = sum(by_task[t] for t in RULER2_SUBTASKS) / len(
                        RULER2_SUBTASKS
                    )
                    if self.config.enable_suite_diagnostics:
                        norm_canonical = {t: float(by_task[t]) / 100.0 for t in RULER2_SUBTASKS}
                        harmonic = compute_fail_loud_harmonic_mean(norm_canonical, RULER2_SUBTASKS)
                        if harmonic is not None:
                            metrics[f"ruler2_suite_harmonic/{rest}"] = harmonic * 100.0

        if extension_groups:
            ext_subset = compute_subset_metrics(extension_groups, subset_key="task", score_fn=self._score_fn)
            ext_suffix_to_values: Dict[str, Dict[str, float]] = {}
            for key, value in ext_subset.items():
                if "/" not in key:
                    continue
                task_name, rest = key.split("/", 1)
                ext_suffix_to_values.setdefault(rest, {})[task_name] = value

            for rest, by_task in ext_suffix_to_values.items():
                if all(t in by_task for t in RULER2_EXTENSION_SUBTASKS):
                    metrics[f"ruler2_ext_avg/{rest}"] = sum(by_task[t] for t in RULER2_EXTENSION_SUBTASKS) / len(
                        RULER2_EXTENSION_SUBTASKS
                    )
                    norm_ext = {t: float(by_task[t]) / 100.0 for t in RULER2_EXTENSION_SUBTASKS}
                    ext_harmonic = compute_fail_loud_harmonic_mean(norm_ext, RULER2_EXTENSION_SUBTASKS)
                    if ext_harmonic is not None:
                        metrics[f"ruler2_ext_harmonic/{rest}"] = ext_harmonic * 100.0

        # Paired tasks: emit arm-specific rates + pair-level delta (never pooled Wilson CI).
        for tname in RULER2_PAIRED_EXTENSION_SUBTASKS:
            task_groups = ext_by_task.get(tname)
            if task_groups:
                metrics.update(compute_paired_arm_metrics(tname, task_groups))

        # Independent binary extension tasks: emit 95% Wilson score CIs (approximate binomial interval)
        # strictly for single-rollout binary {0, 1} rewards.
        for tname in RULER2_INDEPENDENT_EXTENSION_SUBTASKS:
            task_groups = ext_by_task.get(tname)
            if not task_groups:
                continue
            if not all(len(group) == 1 for group in task_groups):
                continue
            rewards = [float(group[0].get("reward", 0.0)) for group in task_groups]
            if not all(r in (0.0, 1.0) for r in rewards):
                continue
            lo, hi = wilson_ci95_from_binary_rewards(rewards)
            metrics[f"{tname}/wilson_ci95_low"] = round(lo * 100.0, 4)
            metrics[f"{tname}/wilson_ci95_high"] = round(hi * 100.0, 4)
            metrics[f"{tname}/n"] = len(rewards)

        return metrics

    def get_key_metrics(self, agent_metrics: Dict[str, Any]) -> Dict[str, Any]:
        key: Dict[str, Any] = {}
        for name in ("mean/input_tokens", "mean/output_tokens"):
            if name in agent_metrics:
                key[name] = agent_metrics[name]
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]"))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}"))
        # Surface the suite-mean if present.
        for k, v in agent_metrics.items():
            if k.startswith(
                ("ruler2_suite_avg/", "ruler2_suite_harmonic/", "ruler2_ext_avg/", "ruler2_ext_harmonic/")
            ):
                key[k] = v
        return key


if __name__ == "__main__":
    Ruler2ResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = Ruler2ResourcesServer.run_webserver()  # noqa: F401
