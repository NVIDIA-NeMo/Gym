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
"""Strict exact-answer verification and diagnostic suite metrics for RULER v2 extensions.

Canonical ``eval_type=ruler2`` / ``eval_type=multichoice`` verification and
canonical ``compute_metrics()`` keys remain unchanged by default. This module adds:
- ``score_exact_single`` for ``eval_type=ruler2_exact`` (requires one anchored
  final-answer field and rejects negation, hedging, competing prior-line or
  inline answer-shaped values, and buried abstentions).
- ``compute_fail_loud_harmonic_mean`` over finite ``[0, 1]`` cell scores
  (returns ``0.0`` if any cell is ``0.0`` and ``None`` if any required cell is
  missing; zero epsilon floor).
- ``wilson_ci95`` and ``wilson_ci95_from_binary_rewards`` for 95% Wilson score
  CIs (approximate binomial interval for independent binary ``{0, 1}`` trials).
- ``compute_paired_arm_metrics`` for correlated paired tasks (arm-specific
  rates and pair-level ``paired_delta`` without pooled binomial CIs).
- ``compute_effective_length`` for relative retention effective context length
  (``L_eff``) over an explicitly declared rung grid.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any


_WILSON_Z_95 = 1.959963984540054

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_BOXED_ANCHORED_RE = re.compile(r"^\\boxed\{([^{}]+)\}\.?$")
_FINAL_LABEL_ONLY_RE = re.compile(r"(?i)^(?:the\s+final\s+answer\s+is|final\s+answer|answer)\s*[:\-]?\s*$")
_FINAL_LABEL_RE = re.compile(r"(?i)^(?:the\s+final\s+answer\s+is|final\s+answer|answer)\s*[:\-]?\s*(.+)$")
_NEGATION_RE = re.compile(
    r"(?i)\b(?:not|never|neither|nor|retracted|cancelled|canceled|formerly|previously|incorrect|wrong)\b"
)
_HEDGE_SEP_RE = re.compile(
    r"(?i)(?:\s+\bor\b\s+|\s+\band\b\s+|/|;|\bupdated\s+to\b|\bchanged\s+from\b|\bwas\b.+\bnow\b)"
)
_ANSWER_SHAPED_RE = re.compile(
    r"\b(?:[A-Za-z]+-[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*|[A-Za-z0-9_]*\d[A-Za-z0-9_-]{2,}|NONE)\b",
    re.IGNORECASE,
)
_PROSE_WORDS = frozenset({"SAYS", "MENTIONS", "QUOTED", "PROBABLY", "MAYBE", "EITHER", "CONTEXT", "IS", "WAS", "ARE"})


def _normalize_single_value(raw: str) -> str:
    return raw.strip().strip("`\"'.,;:()[]{}").strip().upper()


def extract_strict_single_answer(prediction: str) -> tuple[str | None, str | None]:
    """Extract one anchored normalized answer value or reject adversarial/ambiguous outputs.

    Returns ``(normalized_answer, rejection_reason)``.
    """
    text = prediction.strip()
    if not text:
        return None, "empty"

    # Reject negation anywhere in the prediction (e.g. "not 12345", "12345 was retracted").
    if _NEGATION_RE.search(text):
        return None, "negation_or_retraction_clause"

    # Reject hedging or dual answers ("12345 or 67890", "old 11111 updated to 22222").
    if _HEDGE_SEP_RE.search(text):
        return None, "multiple_or_hedged_answers"

    # Reject competing answer-shaped values anywhere in the output (prior lines or inline).
    if len(_ANSWER_SHAPED_RE.findall(text)) > 1:
        return None, "competing_answer_values"

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 2:
        return None, "multi_line_verbose"

    if len(lines) == 2:
        # Allow a two-line response only when line 1 is strictly a bare label header
        # (for example "Final Answer:\nCODE-222222"). Any other prior-line text is rejected.
        if not _FINAL_LABEL_ONLY_RE.match(lines[0]):
            return None, "prior_line_content"
        candidate = lines[1]
        if _FINAL_LABEL_ONLY_RE.match(candidate) or _FINAL_LABEL_RE.match(candidate):
            return None, "duplicate_answer_label"
    else:
        candidate = lines[0]
        label_match = _FINAL_LABEL_RE.match(candidate)
        if label_match:
            candidate = label_match.group(1).strip()

    # If \boxed{...} appears, require it to be the sole anchored payload (no inline prefix/suffix).
    if "\\boxed" in candidate:
        boxed = _BOXED_RE.findall(candidate)
        if len(boxed) > 1:
            return None, "multiple_boxed_answers"
        anchored_box = _BOXED_ANCHORED_RE.fullmatch(candidate)
        if anchored_box is None:
            return None, "inline_unanchored_boxed"
        candidate = anchored_box.group(1)

    norm = _normalize_single_value(candidate)
    if not norm:
        return None, "empty_after_norm"

    # Reject comma-separated multiple candidate values (e.g. "12345, 67890").
    if "," in norm:
        return None, "multiple_comma_answers"

    # Must be a single concise token/phrase (at most 3 words, no explanatory prose).
    words = norm.split()
    if len(words) > 3:
        return None, "excess_prose"

    if len(words) > 1 and any(w in _PROSE_WORDS for w in words):
        return None, "quoted_or_hedged_prose"

    return norm, None


def score_exact_single(prediction: str, expected_answer: str) -> tuple[float, str | None, str | None]:
    """Score a prediction under strict single-answer semantics.

    Returns ``(reward, extracted_answer, rejection_reason)``.
    """
    gold = _normalize_single_value(str(expected_answer))
    extracted, reason = extract_strict_single_answer(prediction)
    if extracted is None:
        return 0.0, None, reason

    # For NONE abstention, reject multi-word phrases even if short ("NO VALUE NONE").
    if gold == "NONE":
        if extracted == "NONE":
            return 1.0, extracted, None
        return 0.0, extracted, "unsupported_answer"

    if extracted == "NONE":
        return 0.0, extracted, "false_abstention"

    if extracted == gold:
        return 1.0, extracted, None
    return 0.0, extracted, "mismatch"


def compute_fail_loud_harmonic_mean(
    cell_scores: Mapping[str, float],
    required_cells: Sequence[str],
    weights: Mapping[str, float] | None = None,
) -> float | None:
    """Weighted fail-loud harmonic mean over a fixed complete set of ``[0, 1]`` cells.

    - Returns ``None`` if ``required_cells`` is empty or any required cell is missing
      (never renormalizes partial runs).
    - Raises ``ValueError`` if any required cell score is non-finite or outside ``[0.0, 1.0]``,
      or if any provided weight is missing, non-finite, or negative.
    - Returns ``0.0`` if any positively weighted cell is ``0.0`` (no silent epsilon floor).
    - Otherwise returns ``(sum w_i) / (sum w_i / s_i)``.
    """
    if not required_cells:
        return None
    for cell in required_cells:
        if cell not in cell_scores:
            return None

    validated_cells: list[tuple[float, float]] = []
    for cell in required_cells:
        raw_score = cell_scores[cell]
        if isinstance(raw_score, bool):
            raise ValueError(f"Cell {cell!r} score must be a float in [0.0, 1.0], got bool {raw_score!r}")
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Cell {cell!r} score must be finite and in [0.0, 1.0], got {score!r}")

        if weights is None:
            weight = 1.0
        else:
            if cell not in weights:
                raise ValueError(f"Missing weight for required cell {cell!r}")
            raw_weight = weights[cell]
            if isinstance(raw_weight, bool):
                raise ValueError(f"Weight for cell {cell!r} must be a non-negative float, got bool {raw_weight!r}")
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"Weight for cell {cell!r} must be finite and >= 0.0, got {weight!r}")

        validated_cells.append((weight, score))

    total_w = 0.0
    inv_sum = 0.0
    for weight, score in validated_cells:
        if weight == 0.0:
            continue
        if score == 0.0:
            return 0.0
        total_w += weight
        inv_sum += weight / score

    if total_w <= 0.0 or inv_sum <= 0.0:
        return None
    return total_w / inv_sum


def wilson_ci95(successes: int | float, n: int) -> tuple[float, float]:
    """95% Wilson score CI (approximate binomial interval for independent binary trials).

    Raises ``ValueError`` if ``n < 0``, if ``successes`` is non-integer (for example,
    summed continuous ``1 - WER`` rewards), or if ``successes`` is outside ``[0, n]``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if isinstance(successes, bool):
        raise ValueError(f"successes must be a non-negative integer count, got bool {successes!r}")
    s_float = float(successes)
    if not math.isfinite(s_float) or not s_float.is_integer():
        raise ValueError(
            f"wilson_ci95 requires integer binary trial counts (binary {{0, 1}} rewards), got successes={successes!r}"
        )
    s_int = int(s_float)
    if s_int < 0 or s_int > n:
        raise ValueError(f"successes must satisfy 0 <= successes <= n, got successes={s_int}, n={n}")
    if n == 0:
        return 0.0, 0.0

    p = s_int / float(n)
    z = _WILSON_Z_95
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = 0.0 if s_int == 0 else max(0.0, center - half)
    hi = 1.0 if s_int == n else min(1.0, center + half)
    return lo, hi


def wilson_ci95_from_binary_rewards(rewards: Sequence[float]) -> tuple[float, float]:
    """Compute 95% Wilson score CI (approximate binomial interval) from independent binary ``{0.0, 1.0}`` rewards."""
    successes = 0
    for idx, raw in enumerate(rewards):
        if isinstance(raw, bool):
            raise ValueError(f"Reward at index {idx} must be numeric 0.0 or 1.0, got bool {raw!r}")
        val = float(raw)
        if not math.isfinite(val) or val not in (0.0, 1.0):
            raise ValueError(
                f"95% Wilson score CI requires strictly binary {{0.0, 1.0}} rewards; got {val!r} at index {idx}"
            )
        successes += int(val)
    return wilson_ci95(successes, len(rewards))


def compute_paired_arm_metrics(
    task_name: str,
    task_groups: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, float | int]:
    """Compute arm-specific accuracy rates and pair-level ``paired_delta`` for paired extension tasks.

    Replaces pooled binomial CIs for correlated paired tasks (``perturbation_niah_v1``
    and ``abstention_qa_v1``) whose rows share ``pair_id`` and haystack context.
    Enforces strict paired cohort integrity: every row must carry an explicit finite
    numeric ``reward`` (never defaulting missing rewards to ``0.0``), a valid ``pair_id``,
    and a unique arm per ``pair_id``, and every ``pair_id`` must have both arms present.
    Both arm rates and ``paired_delta`` are computed strictly over the identical complete
    matched-pair cohort (``n_pairs``), scaled 0-100 to match Gym accuracy metrics.
    """
    if task_name == "perturbation_niah_v1":
        arm_a_label, arm_b_label = "clean", "perturbed"
    elif task_name == "abstention_qa_v1":
        arm_a_label, arm_b_label = "answerable", "unanswerable"
    else:
        raise ValueError(f"Unsupported paired extension task: {task_name!r}")

    if not task_groups:
        return {}

    pairs: dict[str, dict[str, float]] = {}

    for group_idx, group in enumerate(task_groups):
        if not group:
            raise ValueError(f"{task_name}: empty rollout group at index {group_idx}")

        rewards: list[float] = []
        pair_ids: list[str] = []
        arms: list[str] = []

        for r_idx, r in enumerate(group):
            raw_reward = r.get("reward")
            if "reward" not in r or raw_reward is None or isinstance(raw_reward, bool):
                raise ValueError(f"{task_name}: missing or non-numeric reward at group {group_idx}, rollout {r_idx}")
            try:
                val = float(raw_reward)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{task_name}: non-numeric reward {raw_reward!r} at group {group_idx}, rollout {r_idx}"
                ) from exc
            if not math.isfinite(val):
                raise ValueError(f"{task_name}: non-finite reward {val!r} at group {group_idx}, rollout {r_idx}")
            if val not in (0.0, 1.0):
                raise ValueError(
                    f"{task_name}: expected binary reward in {{0.0, 1.0}} at group {group_idx}, rollout {r_idx}; "
                    f"got {val!r}"
                )
            rewards.append(val)

            pid = r.get("pair_id")
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(
                    f"{task_name}: every paired row must carry a non-empty string pair_id "
                    f"(group {group_idx}, rollout {r_idx})"
                )
            pair_ids.append(pid.strip())

            if task_name == "perturbation_niah_v1":
                kind = r.get("perturbation_kind")
                if not isinstance(kind, str) or not kind.strip():
                    raise ValueError(
                        f"{task_name}: missing or invalid perturbation_kind at group {group_idx}, rollout {r_idx}"
                    )
                arms.append(arm_a_label if kind == "none" else arm_b_label)
            else:
                ans_flag = r.get("answerable")
                if not isinstance(ans_flag, bool):
                    raise ValueError(
                        f"{task_name}: missing or non-boolean answerable flag at group {group_idx}, rollout {r_idx}"
                    )
                arms.append(arm_a_label if ans_flag else arm_b_label)

        if len(set(pair_ids)) != 1:
            raise ValueError(
                f"{task_name}: inconsistent pair_id values within group {group_idx}: {sorted(set(pair_ids))}"
            )
        if len(set(arms)) != 1:
            raise ValueError(f"{task_name}: inconsistent arm labels within group {group_idx}: {sorted(set(arms))}")

        pair_id = pair_ids[0]
        arm = arms[0]
        mean_reward = sum(rewards) / len(rewards)

        arm_map = pairs.setdefault(pair_id, {})
        if arm in arm_map:
            raise ValueError(f"{task_name}: duplicate arm {arm!r} for pair_id={pair_id!r}")
        arm_map[arm] = mean_reward

    incomplete = sorted(pid for pid, amap in pairs.items() if arm_a_label not in amap or arm_b_label not in amap)
    if incomplete:
        raise ValueError(f"{task_name}: incomplete pairs missing a matching arm for pair_id(s): {incomplete}")

    ordered_pids = sorted(pairs.keys())
    n_pairs = len(ordered_pids)
    arm_a_scores = [pairs[pid][arm_a_label] for pid in ordered_pids]
    arm_b_scores = [pairs[pid][arm_b_label] for pid in ordered_pids]
    deltas = [(pairs[pid][arm_b_label] - pairs[pid][arm_a_label]) * 100.0 for pid in ordered_pids]

    return {
        f"{task_name}/{arm_a_label}_accuracy": round(100.0 * sum(arm_a_scores) / n_pairs, 4),
        f"{task_name}/{arm_b_label}_accuracy": round(100.0 * sum(arm_b_scores) / n_pairs, 4),
        f"{task_name}/paired_delta": round(sum(deltas) / n_pairs, 4),
        f"{task_name}/n_pairs": n_pairs,
    }


def compute_effective_length(
    scores_by_length: Mapping[int, float],
    baseline_length: int,
    *,
    rung_grid: Sequence[int],
    retention_threshold: float = 0.90,
) -> int | None:
    """Compute relative retention effective context length ``L_eff`` over a declared rung grid.

    Walks the explicitly declared ascending ``rung_grid`` starting at ``baseline_length``
    and returns the largest rung ``L >= baseline_length`` such that EVERY declared rung in
    ``[baseline_length, L]`` was evaluated (no missing intermediate rungs) and achieved at
    least ``retention_threshold * scores_by_length[baseline_length]``.
    """
    if not rung_grid:
        raise ValueError("rung_grid must be a non-empty ascending sequence of positive lengths")
    grid = list(rung_grid)
    for i, rung in enumerate(grid):
        if isinstance(rung, bool) or not isinstance(rung, int) or rung <= 0:
            raise ValueError(f"rung_grid entries must be positive integers, got {rung!r}")
        if i > 0 and rung <= grid[i - 1]:
            raise ValueError(f"rung_grid must be strictly increasing without duplicates: {grid}")

    if baseline_length not in grid:
        raise ValueError(f"baseline_length={baseline_length} is not present in declared rung_grid={grid}")

    if isinstance(retention_threshold, bool) or not math.isfinite(float(retention_threshold)):
        raise ValueError(f"retention_threshold must be finite in (0.0, 1.0], got {retention_threshold!r}")
    threshold = float(retention_threshold)
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"retention_threshold must be in (0.0, 1.0], got {threshold!r}")

    grid_set = set(grid)
    unknown_rungs = sorted(set(scores_by_length.keys()) - grid_set)
    if unknown_rungs:
        raise ValueError(f"scores_by_length contains undeclared rungs not in rung_grid: {unknown_rungs}")

    for length, raw_score in scores_by_length.items():
        if isinstance(raw_score, bool) or not math.isfinite(float(raw_score)) or float(raw_score) < 0.0:
            raise ValueError(f"Invalid score {raw_score!r} for length {length}; expected finite value >= 0.0")

    if baseline_length not in scores_by_length:
        return None
    base_score = float(scores_by_length[baseline_length])
    if base_score <= 0.0:
        return None

    cutoff = threshold * base_score
    best: int | None = None
    for length in grid:
        if length < baseline_length:
            continue
        if length not in scores_by_length:
            # Never skip missing intermediate rungs in the declared ladder.
            break
        if float(scores_by_length[length]) >= cutoff:
            best = length
        else:
            break
    return best
