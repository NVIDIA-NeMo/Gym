# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""
Litmus Answer Scorer -- NeMo Gym Resources Server

Domain-agnostic verifier that scores a model's final answer against a known
``expected_answer``. Domain context is accepted as pass-through metadata and is
never interpreted by the scorer.

What it does
------------
1. Extracts the model's final answer text from the rollout trajectory.
2. Pulls a value out of that text using the row's ``output_regex`` when present,
   otherwise the requested ``answer_format`` regex (the ``fmt_XX`` family).
3. Scores it against ``expected_answer`` using a small ``answer_type`` taxonomy
   that selects the comparison rule.

What it deliberately is NOT
---------------------------
* It is **not** tied to any domain. Domain context fields ride along as
  *pass-through* fields (``model_config = ConfigDict(extra="allow")``) --
  accepted, preserved, echoed back, but never required or interpreted.
* It executes tools **only when configured to**. By default it is a pure
  verifier, and scoring a tool-using rollout is identical to scoring a direct
  one (extract value -> compare). When ``sandbox_provider`` is set, the server
  additionally hosts a single stateful code-execution tool (default name
  ``stateful_python_code_exec``) backed by the provider-neutral
  ``nemo_gym.sandbox`` facade. The sandbox runs commands, not a live kernel, so
  statefulness across calls within a session is emulated by replaying prior
  known-good cells with their output suppressed before each new cell.
* It does **not** read the question. The question lives in
  ``responses_create_params.input`` and is the model's concern; the scorer only
  sees the model's response and ``expected_answer``.

Answer types
------------
``answer_type`` governs how the extracted text is *parsed* into a comparable
value:

* ``float``  -- parsed to float (covers integers too; the int-vs-float
  distinction is a *scoring* concern handled by the reward rule, not parsing).
* ``bool``   -- coerced to 1.0/0.0 (accepts 1/0, true/false, yes/no, ...).
* ``string`` -- the raw captured text.

Reward rules
------------
*How* the parsed value is compared is a separate, swappable concern. Each rule
in ``REWARD_RULES`` scores a predicted value against the expected one and
returns a reward in ``[0.0, 1.0]``:

* ``exact``      -- rounded integer exact match.
* ``isclose``    -- tight numeric equality (``math.isclose``).
* ``abs_window`` -- within an absolute tolerance ``abs_tol``.
* ``rel_window`` -- within a relative tolerance ``rel_tol`` of expected.
* ``bool_eq``    -- boolean equality.
* ``string_eq``  -- normalized string equality (case/whitespace-insensitive).

Each ``answer_type`` maps to a default rule (``_DEFAULT_RULE``). A row may
override it per-row via the ``match`` field -- ``{"rule": <name>, **params}`` --
so a ``float`` answer can be scored with ``isclose`` in one row, as a rounded
integer (``exact``) in another, and within a tolerance window in a third. Custom
rules are added by registering a new entry in ``REWARD_RULES``.

Reward is 0.0 for an unextractable (None) or NaN prediction.

"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Union

from fastapi import Request
from pydantic import ConfigDict

from nemo_gym.client import SESSION_ID_KEY
from nemo_gym.metrics import compute_pass_majority_metrics, highest_k_metrics
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseSeedSessionRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
    lost_session_verification,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FLOAT = "float"
BOOL = "bool"
STRING = "string"
_SUPPORTED_ANSWER_TYPES = {FLOAT, BOOL, STRING}

_TRUE_TOKENS = {"1", "1.0", "true", "yes", "present", "t", "y"}
_FALSE_TOKENS = {"0", "0.0", "false", "no", "absent", "f", "n"}

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

# Answer-format wrapper regexes locate the answer in arbitrary wrapper text.
_ANSWER_FORMAT_REGEXES: dict[str, re.Pattern[str]] = {
    "fmt_00": re.compile(r"\(\((.*?)\)\)", re.S),
    "fmt_01": re.compile(r"\(Answer:\s*(.+?)\)", re.S),
    "fmt_02": re.compile(r"Final answer:\s*\((.+?)\)", re.S),
    "fmt_03": re.compile(r"Answer is\s*\[(.+?)\]", re.S),
    "fmt_04": re.compile(r"\[Answer:\s*(.+?)\]", re.S),
    "fmt_05": re.compile(r"\[\[(.+?)\]\]", re.S),
    "fmt_06": re.compile(r"Correct Answer:\s*\[(.+?)\]", re.S),
    "fmt_07": re.compile(r"\\boxed\{(.+?)\}", re.S),
    "fmt_08": re.compile(r"\\boxed\{(.+?)\}", re.S),
    "fmt_09": re.compile(r"\{\{(.+?)\}\}", re.S),
    "fmt_10": re.compile(r"Answer Value:\s*\{(.+?)\}", re.S),
    "fmt_11": re.compile(r"<<(.+?)>>", re.S),
    "fmt_12": re.compile(r"<<(.+?)>>", re.S),
    "fmt_13": re.compile(r"<(.+?)>", re.S),
    "fmt_14": re.compile(r"<Answer:\s*(.+?)>", re.S),
    "fmt_15": re.compile(r"<final_answer>\s*(.+?)\s*</final_answer>", re.S),
    "fmt_16": re.compile(r"Final Answer:\s*\|\|(.+?)\|\|", re.S),
    "fmt_17": re.compile(r"The answer is:\s*\|(.+?)\|", re.S),
    "fmt_18": re.compile(r"\*\*Answer:\s*(.+?)\*\*", re.S),
    "fmt_19": re.compile(r"\*\*Final answer is:\s*(.+?)\*\*", re.S),
    "fmt_20": re.compile(r"Answer:\s*\*(.+?)\*", re.S),
    "fmt_21": re.compile(r"## Answer:\s*(.+?)\s*##", re.S),
    "fmt_22": re.compile(r"ANSWER IS\s*(.+)"),
    "fmt_23": re.compile(r"Response:\s*(.+)"),
    "fmt_24": re.compile(r"Final Answer\s*->\s*(.+)"),
    "fmt_25": re.compile(r"Final value is:\s*(.+)"),
    "fmt_26": re.compile(r"Correct Answer >>\s*(.+)"),
    "fmt_27": re.compile(r"Answer Value:\s*(.+)"),
    "fmt_28": re.compile(r"Final Answer\s*=\s*(.+)"),
    "fmt_29": re.compile(r"Correct answer is\s*(.+)"),
    "fmt_30": re.compile(r"Final Answer:\s*(.+)"),
}


class LitmusAgentConfig(BaseResourcesServerConfig):
    """Tolerances for scoring numeric answers."""

    name: str = "litmus_agent"
    float_rel_tol: float = 1e-6
    float_abs_tol: float = 1e-6


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class LitmusAgentRunRequest(BaseRunRequest):
    # extra="allow": domain-context fields (source_id, smiles, method, tier,
    # provenance, ...) pass through validated-but-untouched and are echoed back.
    model_config = ConfigDict(extra="allow")

    expected_answer: Union[str, float, int]
    # Selects how the captured answer is parsed.
    answer_type: str
    # Preferred parser: a regex string carried directly on the row (exactly one
    # capture group). When present it wins over ``answer_format``; see
    # extract_predicted_value for the full resolution order.
    output_regex: Optional[str] = None
    answer_format: Optional[str] = None
    # Per-row reward-rule override: {"rule": <name>, **params}. When absent, the
    # default rule for the resolved answer_type (_DEFAULT_RULE) applies.
    match: Optional[Dict[str, Any]] = None


class LitmusAgentVerifyRequest(LitmusAgentRunRequest, BaseVerifyRequest):
    pass


class LitmusAgentVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    predicted_value: Optional[Union[float, str]] = None
    correct: bool = False
    resolved_answer_type: str = ""
    resolved_reward_rule: str = ""
    # |predicted - expected| for float answers with a parseable prediction.
    abs_error: Optional[float] = None


# Fields verify() sets explicitly; passthrough dataset fields sharing these names
# are dropped before the splat so they can't collide (see verify()).
_RESERVED_RESPONSE_FIELDS = frozenset(
    {"reward", "predicted_value", "correct", "resolved_answer_type", "resolved_reward_rule", "abs_error"}
)

# ---------------------------------------------------------------------------
# Helpers: response text extraction
# ---------------------------------------------------------------------------


def _extract_last_assistant_text(body: BaseVerifyRequest) -> str:
    """Concatenate the final assistant message's text from the trajectory."""
    texts: list[str] = []
    for output_item in body.response.output:
        if getattr(output_item, "type", None) == "message" and getattr(output_item, "role", None) == "assistant":
            content = getattr(output_item, "content", None)
            if isinstance(content, list):
                for part in content:
                    t = getattr(part, "text", None)
                    if isinstance(t, str):
                        texts.append(t)
            elif isinstance(content, str):
                texts.append(content)
    return "\n".join(texts).strip()


# ---------------------------------------------------------------------------
# Helpers: answer-type resolution + value extraction
# ---------------------------------------------------------------------------


def resolve_answer_type(answer_type: str) -> str:
    """Validate the row's explicit answer type before scoring."""
    if answer_type not in _SUPPORTED_ANSWER_TYPES:
        raise ValueError(f"Unsupported answer_type={answer_type!r}")
    return answer_type


def _capture_with_pattern(text: str, pattern: re.Pattern[str]) -> Optional[str]:
    """Return the last match of a compiled answer regex, or None.

    Only the last match is considered, so a self-correcting response ("...3,
    actually 5") scores on its final answer. Multi-group patterns collapse to
    their first non-empty group.
    """
    matches = pattern.findall(text)
    if not matches:
        return None
    match = matches[-1]
    if isinstance(match, tuple):
        match = next((group for group in match if group), "")
    return match.strip()


def _raw_capture(text: str, answer_format: str) -> Optional[str]:
    """Return the last match of the named ``fmt_XX`` regex, or None."""
    pattern = _ANSWER_FORMAT_REGEXES.get(answer_format)
    if pattern is None:
        raise ValueError(f"Unsupported answer_format={answer_format!r}")
    return _capture_with_pattern(text, pattern)


def _compile_output_regex(output_regex: str) -> re.Pattern[str]:
    """Compile a per-row ``output_regex``, requiring exactly one capture group.

    Fails loudly on an invalid pattern or a group count other than one so bad
    dataset regexes surface at scoring time instead of silently mis-extracting.
    """
    try:
        pattern = re.compile(output_regex, re.S)
    except re.error as exc:
        raise ValueError(f"Invalid output_regex={output_regex!r}: {exc}") from exc
    if pattern.groups != 1:
        raise ValueError(f"output_regex={output_regex!r} must have exactly one capture group, got {pattern.groups}")
    return pattern


def _parse_bool(inner: str) -> Optional[float]:
    """Coerce a capture into 1.0/0.0, accepting word tokens or 0/1 numerics."""
    token = inner.strip().lower()
    if token in _TRUE_TOKENS:
        return 1.0
    if token in _FALSE_TOKENS:
        return 0.0
    num = _parse_numeric(token)
    if num is None:
        return None
    return 1.0 if num != 0.0 else 0.0


def _parse_numeric(inner: str) -> Optional[float]:
    """Parse a number from a capture; fall back to the last number-like token."""
    inner = inner.strip()
    try:
        return float(inner)
    except (ValueError, TypeError):
        pass
    nums = _NUMBER_RE.findall(inner)
    if nums:
        try:
            return float(nums[-1])
        except ValueError:
            pass
    return None


def extract_predicted_value(
    response: str,
    answer_type: str,
    *,
    output_regex: Optional[str] = None,
    answer_format: Optional[str] = None,
) -> Optional[Union[float, str]]:
    """Extract the model's predicted value from its response text.

    Locates the answer, then coerces it by ``answer_type``: numeric types parse
    to float, ``bool`` to 1.0/0.0, ``string`` returns the raw captured text.

    The answer is located by the first available of, in order:

    1. ``output_regex`` (preferred): a regex carried directly on the row. Must
       compile and have exactly one capture group, else ``ValueError``.
    2. ``answer_format``: look up a regex by ``fmt_XX`` name in the registry
       kept for rows exported without an ``output_regex``. Unknown names raise
       ``ValueError`` so bad data fails loudly.
    3. Double parentheses (``fmt_00``) when neither extractor is specified.

    Returns None when nothing can be extracted.
    """
    if not isinstance(response, str):
        return None
    text = response.strip()

    if output_regex is not None:
        raw = _capture_with_pattern(text, _compile_output_regex(output_regex))
    else:
        fmt = answer_format or "fmt_00"
        raw = _raw_capture(text, fmt)
    if raw is None:
        return None
    if answer_type == STRING:
        return raw
    if answer_type == BOOL:
        return _parse_bool(raw)
    return _parse_numeric(raw)


# ---------------------------------------------------------------------------
# Reward rules
# ---------------------------------------------------------------------------
#
# A reward rule scores a predicted value against the expected one and returns a
# reward in [0.0, 1.0]. Rules are looked up by name in REWARD_RULES; the rule is
# chosen per-row via ``match`` or defaults to _DEFAULT_RULE[answer_type]. Each
# rule accepts **params (so unknown kwargs from a row are tolerated) and the
# server's float tolerances are always supplied as rel_tol/abs_tol defaults.


def _rule_exact(predicted: float, expected: Any, **_: Any) -> float:
    return 1.0 if round(float(predicted)) == round(float(expected)) else 0.0


def _rule_isclose(predicted: float, expected: Any, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6, **_: Any) -> float:
    return 1.0 if math.isclose(float(predicted), float(expected), rel_tol=rel_tol, abs_tol=abs_tol) else 0.0


def _rule_abs_window(predicted: float, expected: Any, *, abs_tol: float = 0.0, **_: Any) -> float:
    return 1.0 if abs(float(predicted) - float(expected)) <= abs_tol else 0.0


def _rule_rel_window(predicted: float, expected: Any, *, rel_tol: float = 0.0, **_: Any) -> float:
    return 1.0 if abs(float(predicted) - float(expected)) <= abs(rel_tol * float(expected)) else 0.0


def _rule_bool_eq(predicted: float, expected: Any, **_: Any) -> float:
    expected_bool = _parse_bool(str(expected))
    return 1.0 if expected_bool is not None and float(predicted) == expected_bool else 0.0


def _rule_string_eq(predicted: Any, expected: Any, **_: Any) -> float:
    return 1.0 if _normalize_str(predicted) == _normalize_str(expected) else 0.0


# Registry of named reward rules. Register a custom rule by adding an entry here.
REWARD_RULES: Dict[str, Callable[..., float]] = {
    "exact": _rule_exact,
    "isclose": _rule_isclose,
    "abs_window": _rule_abs_window,
    "rel_window": _rule_rel_window,
    "bool_eq": _rule_bool_eq,
    "string_eq": _rule_string_eq,
}

# Default reward rule per answer_type, used when a row supplies no ``match``.
# ``float`` defaults to numeric equality; rows wanting rounded-integer matching
# opt in with match={"rule": "exact"}.
_DEFAULT_RULE: Dict[str, str] = {
    FLOAT: "isclose",
    BOOL: "bool_eq",
    STRING: "string_eq",
}


def _normalize_str(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


# ---------------------------------------------------------------------------
# Helpers: reward computation
# ---------------------------------------------------------------------------


def _compute_abs_error(predicted: Any, expected: Any, answer_type: str) -> Optional[float]:
    """|predicted - expected| for continuous rows, else None.

    None also covers an unparseable prediction or a non-numeric expected value,
    so a rollout that produced no answer is excluded from the mean rather than
    scoring an error of 0.
    """
    if answer_type != FLOAT or predicted is None:
        return None
    try:
        error = abs(float(predicted) - float(expected))
    except (TypeError, ValueError):
        return None
    return error if math.isfinite(error) else None


def resolve_reward_rule(answer_type: str, match: Optional[Dict[str, Any]]) -> tuple[str, Dict[str, Any]]:
    """Resolve (rule_name, params) from a per-row ``match`` or the type default.

    A ``match`` overrides the default and must carry a ``rule`` key; its other
    keys are passed to the rule as params. Raises ValueError on a malformed
    ``match`` so misconfigured rows fail loudly rather than scoring 0.0.
    """
    if match:
        rule_name = match.get("rule")
        if not rule_name:
            raise ValueError(f"match={match!r} must include a 'rule' key")
        params = {k: v for k, v in match.items() if k != "rule"}
        return rule_name, params
    return _DEFAULT_RULE[answer_type], {}


def compute_reward(
    predicted: Optional[Union[float, str]],
    expected: Union[str, float, int],
    answer_type: str,
    *,
    match: Optional[Dict[str, Any]] = None,
    float_rel_tol: float = 1e-6,
    float_abs_tol: float = 1e-6,
) -> float:
    """Score a predicted value against the expected one with the resolved rule.

    The comparison rule is resolved independently of ``answer_type``: a per-row
    ``match`` wins, otherwise the answer_type's default rule applies. Returns 0.0
    for an unextractable (None) or NaN prediction.
    """
    if predicted is None:
        return 0.0
    if isinstance(predicted, float) and math.isnan(predicted):
        return 0.0

    rule_name, params = resolve_reward_rule(answer_type, match)
    rule = REWARD_RULES.get(rule_name)
    if rule is None:
        raise ValueError(f"Unsupported reward rule={rule_name!r}; choose from {sorted(REWARD_RULES)}")
    call_params = {"rel_tol": float_rel_tol, "abs_tol": float_abs_tol, **params}
    return float(rule(predicted, expected, **call_params))


# ---------------------------------------------------------------------------
# Resources server
# ---------------------------------------------------------------------------


class LitmusMetrics:
    def compute_metrics(self, tasks: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Aggregate reward/accuracy, grouped by method x answer_type.

        ``method`` is a pass-through field (set by the dataset, e.g.
        direct/mcp-python); it is read here only for grouping, never required.
        Shared pass@k / majority@k / variance metrics are merged in alongside it.
        """
        rollouts = [r for task in tasks for r in task]

        grouped: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
        for r in rollouts:
            method = r.get("method", "unknown") or "unknown"
            atype = r.get("resolved_answer_type") or r.get("answer_type") or "unknown"
            grouped[method][atype].append(r)

        def _stats(group: list) -> Dict[str, Any]:
            rewards = [r["reward"] for r in group]
            corrects = [int(r.get("correct", False)) for r in group]
            return {
                "count": len(group),
                "accuracy": statistics.mean(corrects),
                "mean_reward": statistics.mean(rewards),
            }

        def _mae_stats(group: list) -> Dict[str, Any]:
            # `mae_count` < `count` means rollouts were skipped (non-continuous
            # property type, or no parseable answer); read MAE alongside it.
            errors = [r["abs_error"] for r in group if isinstance(r.get("abs_error"), (int, float))]
            if not errors:
                return {"mae": None, "mae_count": 0}
            return {"mae": statistics.mean(errors), "mae_count": len(errors)}

        result: Dict[str, Any] = {}
        for method in sorted(grouped):
            method_rollouts = [r for g in grouped[method].values() for r in g]
            by_atype = {atype: _stats(g) for atype, g in sorted(grouped[method].items())}
            result[method] = {**_stats(method_rollouts), "by_answer_type": by_atype}

        by_property: Dict[str, list] = defaultdict(list)
        for r in rollouts:
            by_property[r.get("property", "unknown") or "unknown"].append(r)

        result["by_property"] = {
            prop: {**_stats(group), **_mae_stats(group)} for prop, group in sorted(by_property.items())
        }

        result.update(compute_pass_majority_metrics(tasks, score_fn=self._score_fn, answer_key="predicted_value")[0])
        return result

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        keys = {"mean/reward", "mean/correct", "mean/abs_error", "mean/input_tokens", "mean/output_tokens"}
        key = {k: v for k, v in agent_metrics.items() if k in keys}
        key.update(highest_k_metrics(agent_metrics, "pass@1[avg-of-{k}]", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "pass@{k}", score_names=["accuracy"]))
        key.update(highest_k_metrics(agent_metrics, "majority@{k}", score_names=["accuracy"]))
        return key


class LitmusAgentResourcesServer(LitmusMetrics, SimpleResourcesServer):
    config: LitmusAgentConfig

    def has_session_state(self, session_id: str) -> bool:
        return False

    async def initialize_session_state(self, session_id: str, body: BaseSeedSessionRequest) -> None:
        """The answer scorer needs only the submitted request."""

    async def release_session_state(self, session_id: str) -> None:
        """Only Gym's session fence persists for verifier-only rows."""

    # -- verification -------------------------------------------------------

    async def verify(self, body: LitmusAgentVerifyRequest, request: Request = None) -> LitmusAgentVerifyResponse:
        """Score through the base route, retaining direct ``verify(body)`` calls for request-only grading.

        FastAPI supplies the request for HTTP calls, which also release the session through the shared lifecycle.
        """
        if request is None:
            return await self._score(body)
        return await self._verify_and_cleanup(request, body)

    async def _verify_and_cleanup(
        self,
        request: Request,
        body: LitmusAgentVerifyRequest,
    ) -> LitmusAgentVerifyResponse:
        """Score, then release the rollout's identity and any lazily created sandbox.

        End of a rollout is the natural point to drop the session's sandbox so
        it does not leak; scoring is delegated unchanged to ``_score``.
        """
        session_id = request.session[SESSION_ID_KEY]
        async with self.verifying(session_id, allow_missing=True) as verification:
            if verification.is_lost:
                # An Environment Server verifies before it closes, so this verify is out of order; mask it.
                passthrough = {k: v for k, v in body.model_dump().items() if k not in _RESERVED_RESPONSE_FIELDS}
                return LitmusAgentVerifyResponse(
                    **(passthrough | lost_session_verification(f"litmus_agent session {session_id} is closed"))
                )
            # The retry request carries the answer and grading data; no sandbox state is required.
            verification.retain(None)
            return await self._score(body)

    async def _score(self, body: LitmusAgentVerifyRequest) -> LitmusAgentVerifyResponse:
        answer_type = resolve_answer_type(body.answer_type)

        text = _extract_last_assistant_text(body)
        predicted = extract_predicted_value(
            text,
            answer_type,
            output_regex=body.output_regex,
            answer_format=body.answer_format,
        )
        rule_name, _ = resolve_reward_rule(answer_type, body.match)
        reward = compute_reward(
            predicted,
            body.expected_answer,
            answer_type,
            match=body.match,
            float_rel_tol=self.config.float_rel_tol,
            float_abs_tol=self.config.float_abs_tol,
        )

        # model_dump() carries every extra="allow" passthrough field. Drop any
        # that collide with the fields we set explicitly below: a dataset row is
        # free to carry a passthrough field named e.g. "reward" or "correct", and
        # splatting both would raise TypeError (multiple values for keyword) and
        # 500 the endpoint instead of scoring the rollout.
        passthrough = {k: v for k, v in body.model_dump().items() if k not in _RESERVED_RESPONSE_FIELDS}

        return LitmusAgentVerifyResponse(
            **passthrough,
            reward=reward,
            predicted_value=predicted,
            correct=reward == 1.0,
            resolved_answer_type=answer_type,
            resolved_reward_rule=rule_name,
            abs_error=_compute_abs_error(predicted, body.expected_answer, answer_type),
        )

    @staticmethod
    def _score_fn(r: Dict[str, Any]) -> Dict[str, float]:
        return {"accuracy": float(r.get("correct", False))}


if __name__ == "__main__":
    LitmusAgentResourcesServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    # With num_workers > 1, uvicorn imports this module in each worker and serves its module-level `app`.
    app = LitmusAgentResourcesServer.run_webserver()  # noqa: F401
