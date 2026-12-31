# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Harness-agnostic context watermark, compaction, and model/effort switch telemetry.

Aggregates per-rollout and run-level metrics from captured model exchanges across
all harnesses (Codex, Pi, OpenCode, Claude Code) and API dialects (Responses,
Chat Completions, Anthropic Messages).

``compaction_count`` tracks explicit wire-level compaction protocol signals (such as
Responses ``compaction`` items or ``request.metadata.purpose`` set to ``compaction`` /
``compaction_summary``). Client-side harness compaction that rewrites history without
emitting wire-level compaction items reports ``compaction_count == 0`` and surfaces
through heuristic ``context_drop_count``.
"""

from __future__ import annotations

import atexit
import fcntl
import json
import logging
import math
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import orjson

from nemo_gym.models.capture_format import BLOB_DIR_NAME, CaptureDecodeError, CaptureReader
from nemo_gym.trajectory.model_call_record import _cache_signal, extract_token_stats


logger = logging.getLogger(__name__)

TELEMETRY_FILENAME = "context-telemetry.json"
DEFAULT_COMPACTION_MIN_TOKENS = 16_000
DEFAULT_COMPACTION_DROP_RATIO = 0.20
DEFAULT_LOG_INTERVAL_SECONDS = 30.0
DEFAULT_FLUSH_INTERVAL_SECONDS = 10.0
DEFAULT_FLUSH_LOCK_TIMEOUT_SECONDS = 0.5


@dataclass(frozen=True)
class ExchangeUsage:
    input_tokens: int
    output_tokens: int
    cached_tokens: int | None = None
    reasoning_tokens: int = 0


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and math.isfinite(value) and value >= 0:
        return int(value)
    return None


def extract_usage(exchange: Mapping[str, Any]) -> ExchangeUsage | None:
    """Extract normalized token usage from a captured exchange across API dialects.

    Delegates prompt-size and cache-read normalization to
    ``nemo_gym.trajectory.model_call_record`` so mixed Chat Completions + Anthropic
    gateway payloads stay consistent with trajectory records and missing cache counts
    remain ``None`` instead of being treated as zero.
    """
    response = exchange.get("response")
    if not isinstance(response, Mapping):
        return None
    usage = response.get("usage")
    if not isinstance(usage, Mapping):
        return None

    stats = extract_token_stats(usage)
    tokens_in = stats["tokens_in"]
    if tokens_in is None:
        return None
    _, cached = _cache_signal(usage)
    return ExchangeUsage(
        input_tokens=tokens_in,
        output_tokens=stats["tokens_out"] or 0,
        cached_tokens=cached,
        reasoning_tokens=stats["tokens_reasoning"] or 0,
    )


def extract_requested_model(exchange: Mapping[str, Any]) -> str | None:
    """Extract the model name sent by the client/harness in the request."""
    request = exchange.get("request")
    if isinstance(request, Mapping):
        model = request.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return None


def extract_served_model(exchange: Mapping[str, Any]) -> str | None:
    """Extract the actual backend model name reported in the response (supports gateway routing)."""
    response = exchange.get("response")
    if isinstance(response, Mapping):
        model = response.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return None


def extract_model(exchange: Mapping[str, Any]) -> str | None:
    """Extract the effective model name: served response.model first, fallback to request.model."""
    return extract_served_model(exchange) or extract_requested_model(exchange)


def extract_reasoning_effort(exchange: Mapping[str, Any]) -> str | None:
    """Extract reasoning effort from Responses or Chat Completions request payload."""
    request = exchange.get("request")
    if not isinstance(request, Mapping):
        return None
    reasoning = request.get("reasoning")
    if isinstance(reasoning, Mapping):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort.strip():
            return effort.strip()
    effort = request.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip()
    return None


@dataclass
class BucketStats:
    turns: int = 0
    usage_turns: int = 0
    input_tokens: int = 0
    cache_measured_input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    peak_input_tokens: int = 0

    def add(self, usage: ExchangeUsage | None) -> None:
        self.turns += 1
        if usage is not None:
            self.usage_turns += 1
            self.input_tokens += usage.input_tokens
            if usage.cached_tokens is not None:
                self.cached_tokens += usage.cached_tokens
                self.cache_measured_input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.reasoning_tokens += usage.reasoning_tokens
            if usage.input_tokens > self.peak_input_tokens:
                self.peak_input_tokens = usage.input_tokens

    def to_dict(self) -> dict[str, Any]:
        cache_hit_rate = (
            round(self.cached_tokens / self.cache_measured_input_tokens, 4)
            if self.cache_measured_input_tokens > 0
            else None
        )
        return {
            "turns": self.turns,
            "usage_turns": self.usage_turns,
            "input_tokens": self.input_tokens,
            "cache_measured_input_tokens": self.cache_measured_input_tokens,
            "cached_tokens": self.cached_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "peak_input_tokens": self.peak_input_tokens if self.usage_turns > 0 else None,
            "cache_hit_rate": cache_hit_rate,
        }


def detect_explicit_compactions(exchange: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    """Detect explicit wire-level compaction signals as (source, compaction_id) pairs.

    Items in ``response.output`` are always considered newly produced. Items replayed in
    ``request.input`` are only returned when they carry an ``id`` so callers can deduplicate
    them per session and avoid counting the same compaction on every subsequent turn.
    Client-side harness compaction that does not emit wire-level compaction items returns
    an empty list and is instead captured via ``context_drop_count``.
    """
    found: list[tuple[str, str | None]] = []

    explicit = exchange.get("compaction_source")
    if isinstance(explicit, str) and explicit.strip():
        cid = exchange.get("compaction_id")
        found.append((explicit.strip(), cid.strip() if isinstance(cid, str) and cid.strip() else None))

    request = exchange.get("request")
    if isinstance(request, Mapping):
        metadata = request.get("metadata")
        if isinstance(metadata, Mapping):
            purpose = metadata.get("purpose")
            if isinstance(purpose, str) and purpose.strip().lower() in ("compaction", "compaction_summary"):
                found.append((f"request_purpose:{purpose.strip().lower()}", None))
        req_input = request.get("input")
        if isinstance(req_input, list):
            for item in req_input:
                if isinstance(item, Mapping) and item.get("type") == "compaction":
                    cid = item.get("id")
                    if isinstance(cid, str) and cid.strip():
                        found.append(("responses_compaction_item", cid.strip()))

    response = exchange.get("response")
    if isinstance(response, Mapping):
        resp_output = response.get("output")
        if isinstance(resp_output, list):
            for item in resp_output:
                if isinstance(item, Mapping) and item.get("type") == "compaction":
                    cid = item.get("id")
                    found.append(
                        ("responses_compaction_item", cid.strip() if isinstance(cid, str) and cid.strip() else None)
                    )

    return found


def _is_successful_exchange(exchange: Mapping[str, Any], usage: ExchangeUsage | None) -> bool:
    if exchange.get("error_category") is not None:
        return False
    status_code = _as_int(exchange.get("status_code"))
    if status_code is not None and not (200 <= status_code < 300):
        return False
    return usage is not None or isinstance(exchange.get("response"), Mapping)


def _nonempty_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _comparison_scope_key(exchange: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(call_owner, scope_key)`` for adjacent-turn comparisons.

    Verifier/judge calls carry ``verifier_invocation_id`` and are isolated from policy
    calls so a judge call never registers as a policy model switch or context drop.
    Policy calls are scoped by agent identity and ``client_session_id``.
    """
    session_id = _nonempty_str(exchange.get("client_session_id")) or "__default__"
    verifier_id = _nonempty_str(exchange.get("verifier_invocation_id"))
    if verifier_id is not None:
        return "verifier", f"verifier:{verifier_id}:{session_id}"
    agent_id = (
        _nonempty_str(exchange.get("agent_instance"))
        or _nonempty_str(exchange.get("caller_server"))
        or _nonempty_str(exchange.get("agent_kind"))
        or "__default_agent__"
    )
    return "policy", f"policy:{agent_id}:{session_id}"


@dataclass
class RolloutTelemetry:
    rollout_id: str
    agent_kind: str | None = None
    turn_count: int = 0
    usage_turn_count: int = 0
    peak_input_tokens: int = 0
    last_input_tokens: int = 0
    total_input_tokens: int = 0
    cache_measured_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0
    total_reasoning_tokens: int = 0
    context_length_exceeded_count: int = 0
    context_drop_count: int = 0
    total_tokens_dropped: int = 0
    context_drop_events: list[dict[str, Any]] = field(default_factory=list)
    compaction_count: int = 0
    total_tokens_reclaimed: int = 0
    compaction_events: list[dict[str, Any]] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    last_input_by_session: dict[str, int] = field(default_factory=dict)
    seen_compaction_ids: set[tuple[str, str]] = field(default_factory=set)
    initial_model: str | None = None
    last_model: str | None = None
    last_model_by_session: dict[str, str] = field(default_factory=dict)
    last_requested_model_by_session: dict[str, str] = field(default_factory=dict)
    last_served_model_by_session: dict[str, str] = field(default_factory=dict)
    last_successful_model_by_session: dict[str, str] = field(default_factory=dict)
    models_used: list[str] = field(default_factory=list)
    model_switch_count: int = 0
    successful_model_switch_count: int = 0
    model_switch_events: list[dict[str, Any]] = field(default_factory=list)
    initial_effort: str | None = None
    last_effort: str | None = None
    last_effort_by_session: dict[str, str] = field(default_factory=dict)
    last_successful_effort_by_session: dict[str, str] = field(default_factory=dict)
    effort_switch_count: int = 0
    successful_effort_switch_count: int = 0
    effort_switch_events: list[dict[str, Any]] = field(default_factory=list)
    by_model: dict[str, BucketStats] = field(default_factory=dict)
    by_effort: dict[str, BucketStats] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        has_usage = self.usage_turn_count > 0
        mean_in = round(self.total_input_tokens / self.usage_turn_count, 1) if has_usage else None
        cache_hit = (
            round(self.total_cached_tokens / self.cache_measured_input_tokens, 4)
            if self.cache_measured_input_tokens > 0
            else None
        )
        return {
            "rollout_id": self.rollout_id,
            "agent_kind": self.agent_kind,
            "turn_count": self.turn_count,
            "usage_turn_count": self.usage_turn_count,
            "peak_input_tokens": self.peak_input_tokens if has_usage else None,
            "last_input_tokens": self.last_input_tokens if has_usage else None,
            "mean_input_tokens": mean_in,
            "total_input_tokens": self.total_input_tokens,
            "cache_measured_input_tokens": self.cache_measured_input_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "cache_hit_rate": cache_hit,
            "context_length_exceeded_count": self.context_length_exceeded_count,
            "context_drop_count": self.context_drop_count,
            "total_tokens_dropped": self.total_tokens_dropped,
            "context_drop_events": list(self.context_drop_events),
            "compaction_count": self.compaction_count,
            "total_tokens_reclaimed": self.total_tokens_reclaimed,
            "compaction_events": list(self.compaction_events),
            "timeline": list(self.timeline),
            "initial_model": self.initial_model,
            "last_model": self.last_model,
            "models_used": list(self.models_used),
            "model_switch_count": self.model_switch_count,
            "successful_model_switch_count": self.successful_model_switch_count,
            "model_switch_events": list(self.model_switch_events),
            "initial_effort": self.initial_effort,
            "last_effort": self.last_effort,
            "effort_switch_count": self.effort_switch_count,
            "successful_effort_switch_count": self.successful_effort_switch_count,
            "effort_switch_events": list(self.effort_switch_events),
            "by_model": {k: v.to_dict() for k, v in self.by_model.items()},
            "by_effort": {k: v.to_dict() for k, v in self.by_effort.items()},
        }


def _percentile(sorted_values: list[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(sorted_values[low])
    weight = rank - low
    return round(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight, 1)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _try_flock_within(fd: int, timeout_s: float) -> bool:
    """Acquire an exclusive flock without blocking past ``timeout_s`` seconds."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(0.01, remaining))


class ContextTelemetryTracker:
    """Thread-safe tracker for context watermark, compaction, and model/effort switches."""

    def __init__(
        self,
        *,
        summary_path: Path | None = None,
        compaction_min_tokens: int | None = None,
        compaction_drop_ratio: float | None = None,
        log_interval_seconds: float | None = None,
        flush_interval_seconds: float | None = None,
        emit_logs: bool = True,
        async_flush: bool = False,
        flush_lock_timeout_seconds: float | None = None,
    ) -> None:
        self._summary_path = summary_path
        self._compaction_min_tokens = (
            compaction_min_tokens
            if compaction_min_tokens is not None
            else _env_int("NEMO_GYM_COMPACTION_MIN_TOKENS", DEFAULT_COMPACTION_MIN_TOKENS)
        )
        self._compaction_drop_ratio = (
            compaction_drop_ratio
            if compaction_drop_ratio is not None
            else _env_float("NEMO_GYM_COMPACTION_DROP_RATIO", DEFAULT_COMPACTION_DROP_RATIO)
        )
        self._log_interval_seconds = (
            log_interval_seconds
            if log_interval_seconds is not None
            else _env_float("NEMO_GYM_TELEMETRY_LOG_INTERVAL_S", DEFAULT_LOG_INTERVAL_SECONDS)
        )
        self._flush_interval_seconds = (
            flush_interval_seconds
            if flush_interval_seconds is not None
            else _env_float("NEMO_GYM_TELEMETRY_FLUSH_INTERVAL_S", DEFAULT_FLUSH_INTERVAL_SECONDS)
        )
        self._emit_logs = emit_logs
        self._async_flush = async_flush
        self._flush_lock_timeout_s = (
            flush_lock_timeout_seconds
            if flush_lock_timeout_seconds is not None
            else _env_float("NEMO_GYM_TELEMETRY_FLUSH_LOCK_TIMEOUT_S", DEFAULT_FLUSH_LOCK_TIMEOUT_SECONDS)
        )
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._rollouts: dict[str, RolloutTelemetry] = {}
        self._dirty_rollouts: set[str] = set()
        self._last_log_mono = 0.0
        self._last_flush_mono = 0.0
        self._dirty_since_log = False
        self._dirty_since_flush = False
        self._flush_event = threading.Event()
        self._stop_event = threading.Event()
        self._flush_thread: threading.Thread | None = None
        if self._summary_path is not None:
            self_ref = weakref.ref(self)

            def _flush_on_exit() -> None:
                tracker = self_ref()
                if tracker is not None:
                    try:
                        tracker._stop_event.set()
                        tracker._flush_event.set()
                        tracker.flush()
                    except Exception:
                        pass

            atexit.register(_flush_on_exit)

    def _ensure_flush_thread_locked(self) -> None:
        if self._flush_thread is None or not self._flush_thread.is_alive():
            thread = threading.Thread(
                target=self._flush_worker,
                name="context-telemetry-flush",
                daemon=True,
            )
            self._flush_thread = thread
            thread.start()

    def _flush_worker(self) -> None:
        while not self._stop_event.is_set():
            self._flush_event.wait(timeout=1.0)
            self._flush_event.clear()
            if self._stop_event.is_set():
                break
            try:
                self.flush()
            except Exception:
                logger.debug("Async context telemetry flush failed", exc_info=True)

    def record_exchange(self, rollout_id: str, exchange: Mapping[str, Any]) -> None:
        """Ingest one captured model exchange. Best-effort and never raises."""
        try:
            self._record_exchange_inner(rollout_id, exchange)
        except Exception:
            logger.debug("Context telemetry update skipped for rollout %s", rollout_id, exc_info=True)

    def _record_exchange_inner(self, rollout_id: str, exchange: Mapping[str, Any]) -> None:
        usage = extract_usage(exchange)
        requested_model = extract_requested_model(exchange)
        served_model = extract_served_model(exchange)
        model = served_model or requested_model
        is_successful = _is_successful_exchange(exchange, usage)
        effort = extract_reasoning_effort(exchange)
        compaction_candidates = detect_explicit_compactions(exchange)
        agent_kind = exchange.get("agent_kind") if isinstance(exchange.get("agent_kind"), str) else None
        session_id = exchange.get("client_session_id") if isinstance(exchange.get("client_session_id"), str) else None
        call_owner, session_key = _comparison_scope_key(exchange)
        status_code = _as_int(exchange.get("status_code"))
        latency_ms = exchange.get("latency_ms") if isinstance(exchange.get("latency_ms"), (int, float)) else None
        is_ctx_exceeded = exchange.get("error_category") == "context_length_exceeded"

        now_mono = time.monotonic()
        context_drop_event: dict[str, Any] | None = None
        new_compaction_events: list[dict[str, Any]] = []
        model_switch_event: dict[str, Any] | None = None
        effort_switch_event: dict[str, Any] | None = None
        should_log_summary = False
        should_flush = False
        summary_payload: dict[str, Any] | None = None

        with self._lock:
            state = self._rollouts.get(rollout_id)
            if state is None:
                state = RolloutTelemetry(rollout_id=rollout_id, agent_kind=agent_kind)
                self._rollouts[rollout_id] = state
            elif state.agent_kind is None and agent_kind is not None:
                state.agent_kind = agent_kind

            state.turn_count += 1
            turn = state.turn_count
            if is_ctx_exceeded:
                state.context_length_exceeded_count += 1

            prev_session_in = state.last_input_by_session.get(session_key)
            if usage is not None:
                if (
                    prev_session_in is not None
                    and prev_session_in >= self._compaction_min_tokens
                    and usage.input_tokens > 0
                    and usage.input_tokens <= prev_session_in * (1.0 - self._compaction_drop_ratio)
                ):
                    dropped = prev_session_in - usage.input_tokens
                    drop_ratio = round(dropped / prev_session_in, 4)
                    context_drop_event = {
                        "turn": turn,
                        "session_id": session_id,
                        "before_input_tokens": prev_session_in,
                        "after_input_tokens": usage.input_tokens,
                        "dropped_tokens": dropped,
                        "drop_ratio": drop_ratio,
                    }
                    state.context_drop_count += 1
                    state.total_tokens_dropped += dropped
                    state.context_drop_events.append(context_drop_event)

                state.usage_turn_count += 1
                state.last_input_tokens = usage.input_tokens
                state.last_input_by_session[session_key] = usage.input_tokens
                if usage.input_tokens > state.peak_input_tokens:
                    state.peak_input_tokens = usage.input_tokens
                state.total_input_tokens += usage.input_tokens
                if usage.cached_tokens is not None:
                    state.total_cached_tokens += usage.cached_tokens
                    state.cache_measured_input_tokens += usage.input_tokens
                state.total_output_tokens += usage.output_tokens
                state.total_reasoning_tokens += usage.reasoning_tokens

            if compaction_candidates:
                for c_source, c_id in compaction_candidates:
                    if c_id is not None:
                        dedup_key = (session_key, c_id)
                        if dedup_key in state.seen_compaction_ids:
                            continue
                        state.seen_compaction_ids.add(dedup_key)
                    reclaimed = (
                        max(0, prev_session_in - usage.input_tokens)
                        if (prev_session_in is not None and usage is not None)
                        else 0
                    )
                    ev = {
                        "turn": turn,
                        "source": c_source,
                        "compaction_id": c_id,
                        "session_id": session_id,
                        "before_input_tokens": prev_session_in,
                        "after_input_tokens": usage.input_tokens if usage is not None else None,
                        "reclaimed_tokens": reclaimed,
                    }
                    state.compaction_count += 1
                    state.total_tokens_reclaimed += reclaimed
                    state.compaction_events.append(ev)
                    new_compaction_events.append(ev)

            compaction_source = new_compaction_events[0]["source"] if new_compaction_events else None

            state.timeline.append(
                {
                    "turn": turn,
                    "input_tokens": usage.input_tokens if usage is not None else None,
                    "cached_tokens": usage.cached_tokens if usage is not None else None,
                    "output_tokens": usage.output_tokens if usage is not None else None,
                    "latency_ms": round(float(latency_ms), 1) if latency_ms is not None else None,
                    "status_code": status_code,
                    "model": model,
                    "requested_model": requested_model,
                    "served_model": served_model,
                    "effort": effort,
                    "session_id": session_id,
                    "call_owner": call_owner,
                    "context_drop": context_drop_event is not None,
                    "compaction_source": compaction_source,
                }
            )

            ctx_tokens = usage.input_tokens if usage is not None else state.last_input_tokens

            if model is not None:
                if state.initial_model is None:
                    state.initial_model = model
                if model not in state.models_used:
                    state.models_used.append(model)
                prev_session_model = state.last_model_by_session.get(session_key)
                prev_session_req = state.last_requested_model_by_session.get(session_key)
                prev_session_served = state.last_served_model_by_session.get(session_key)
                if prev_session_model is not None and model != prev_session_model:
                    if prev_session_req is not None and requested_model is not None:
                        if requested_model != prev_session_req:
                            routing_layer = "harness"
                        elif (
                            prev_session_served is not None
                            and served_model is not None
                            and served_model != prev_session_served
                        ):
                            routing_layer = "gateway"
                        else:
                            routing_layer = "unknown"
                    else:
                        routing_layer = "unknown"
                    model_switch_event = {
                        "turn": turn,
                        "session_id": session_id,
                        "from_model": prev_session_model,
                        "to_model": model,
                        "prev_requested_model": prev_session_req,
                        "requested_model": requested_model,
                        "served_model": served_model,
                        "routing_layer": routing_layer,
                        "successful": is_successful,
                        "input_tokens": ctx_tokens,
                    }
                    state.model_switch_count += 1
                    state.model_switch_events.append(model_switch_event)
                state.last_model = model
                state.last_model_by_session[session_key] = model
                if requested_model is not None:
                    state.last_requested_model_by_session[session_key] = requested_model
                if served_model is not None:
                    state.last_served_model_by_session[session_key] = served_model
                if is_successful:
                    prev_succ = state.last_successful_model_by_session.get(session_key)
                    if prev_succ is not None and model != prev_succ:
                        state.successful_model_switch_count += 1
                    state.last_successful_model_by_session[session_key] = model
                bucket = state.by_model.get(model)
                if bucket is None:
                    bucket = BucketStats()
                    state.by_model[model] = bucket
                bucket.add(usage)

            if effort is not None:
                if state.initial_effort is None:
                    state.initial_effort = effort
                prev_session_effort = state.last_effort_by_session.get(session_key)
                if prev_session_effort is not None and effort != prev_session_effort:
                    effort_switch_event = {
                        "turn": turn,
                        "session_id": session_id,
                        "from_effort": prev_session_effort,
                        "to_effort": effort,
                        "successful": is_successful,
                        "input_tokens": ctx_tokens,
                    }
                    state.effort_switch_count += 1
                    state.effort_switch_events.append(effort_switch_event)
                state.last_effort = effort
                state.last_effort_by_session[session_key] = effort
                if is_successful:
                    prev_succ_effort = state.last_successful_effort_by_session.get(session_key)
                    if prev_succ_effort is not None and effort != prev_succ_effort:
                        state.successful_effort_switch_count += 1
                    state.last_successful_effort_by_session[session_key] = effort
                ebucket = state.by_effort.get(effort)
                if ebucket is None:
                    ebucket = BucketStats()
                    state.by_effort[effort] = ebucket
                ebucket.add(usage)

            self._dirty_since_log = True
            self._dirty_since_flush = True
            self._dirty_rollouts.add(rollout_id)
            notable_event = (
                context_drop_event is not None
                or bool(new_compaction_events)
                or model_switch_event is not None
                or effort_switch_event is not None
            )

            if (
                self._emit_logs
                and self._log_interval_seconds > 0
                and (self._last_log_mono == 0.0 or now_mono - self._last_log_mono >= self._log_interval_seconds)
            ):
                should_log_summary = True
                self._last_log_mono = now_mono
                self._dirty_since_log = False

            if self._summary_path is not None and (
                notable_event
                or self._last_flush_mono == 0.0
                or now_mono - self._last_flush_mono >= self._flush_interval_seconds
            ):
                self._last_flush_mono = now_mono
                if self._async_flush:
                    self._ensure_flush_thread_locked()
                    self._flush_event.set()
                    dirty_for_flush = set()
                else:
                    should_flush = True
                    self._dirty_since_flush = False
                    dirty_for_flush = set(self._dirty_rollouts)
                    self._dirty_rollouts.clear()
            else:
                dirty_for_flush = set()

            if should_log_summary or should_flush:
                summary_payload = self._snapshot_locked()

        if self._emit_logs:
            if context_drop_event is not None:
                logger.info(
                    "[context-telemetry] context-drop rollout=%s turn=%d %d->%d (-%.1f%%, dropped=%d)",
                    rollout_id,
                    context_drop_event["turn"],
                    context_drop_event["before_input_tokens"],
                    context_drop_event["after_input_tokens"],
                    context_drop_event["drop_ratio"] * 100.0,
                    context_drop_event["dropped_tokens"],
                )
            for compaction_event in new_compaction_events:
                logger.info(
                    "[context-telemetry] compaction rollout=%s turn=%d source=%s %s->%s (reclaimed=%d)",
                    rollout_id,
                    compaction_event["turn"],
                    compaction_event["source"],
                    compaction_event["before_input_tokens"],
                    compaction_event["after_input_tokens"],
                    compaction_event["reclaimed_tokens"],
                )
            if model_switch_event is not None:
                logger.info(
                    "[context-telemetry] model-switch rollout=%s turn=%d %s -> %s (ctx=%d)",
                    rollout_id,
                    model_switch_event["turn"],
                    model_switch_event["from_model"],
                    model_switch_event["to_model"],
                    model_switch_event["input_tokens"],
                )
            if effort_switch_event is not None:
                logger.info(
                    "[context-telemetry] effort-switch rollout=%s turn=%d %s -> %s (ctx=%d)",
                    rollout_id,
                    effort_switch_event["turn"],
                    effort_switch_event["from_effort"],
                    effort_switch_event["to_effort"],
                    effort_switch_event["input_tokens"],
                )
            if should_log_summary and summary_payload is not None:
                pmax = summary_payload["peak_input_tokens_max"]
                pp50 = summary_payload["peak_input_tokens_p50"]
                chr_val = summary_payload["cache_hit_rate"]
                logger.info(
                    "[context-telemetry] rollouts=%d turns=%d peak_ctx_max=%s peak_ctx_p50=%s "
                    "cache=%s drops=%d compacts=%d model_switches=%d effort_switches=%d",
                    summary_payload["rollout_count"],
                    summary_payload["total_turns"],
                    f"{pmax / 1000.0:.1f}k" if pmax is not None else "N/A",
                    f"{pp50 / 1000.0:.1f}k" if pp50 is not None else "N/A",
                    f"{chr_val * 100.0:.1f}%" if chr_val is not None else "N/A",
                    summary_payload["total_context_drops"],
                    summary_payload["total_compactions"],
                    summary_payload["total_model_switches"],
                    summary_payload["total_effort_switches"],
                )

        if should_flush and summary_payload is not None and self._summary_path is not None:
            if not self._flush_merged_to_disk(self._summary_path, summary_payload, dirty_for_flush):
                with self._lock:
                    self._dirty_rollouts.update(dirty_for_flush)
                    self._dirty_since_flush = True

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent JSON-serializable summary of all tracked rollouts."""
        with self._lock:
            return self._snapshot_locked()

    def flush(self) -> Path | None:
        """Force-write the current telemetry summary to disk if summary_path is configured."""
        if self._summary_path is None:
            return None
        with self._flush_lock:
            with self._lock:
                if not self._dirty_rollouts:
                    self._dirty_since_flush = False
                    return self._summary_path if self._summary_path.exists() else None
                payload = self._snapshot_locked()
                self._dirty_since_flush = False
                dirty = set(self._dirty_rollouts)
                self._dirty_rollouts.clear()
            if not self._flush_merged_to_disk(self._summary_path, payload, dirty):
                with self._lock:
                    self._dirty_rollouts.update(dirty)
                    self._dirty_since_flush = True
        return self._summary_path

    def _flush_merged_to_disk(
        self,
        path: Path,
        local_payload: Mapping[str, Any],
        dirty_rollouts: set[str],
    ) -> bool:
        """Merge dirty rollouts into any existing on-disk summary under an exclusive flock.

        When multiple model servers or uvicorn workers share the same capture directory, each
        process updates only the rollouts it touched (rebuilding from the authoritative
        ``<rollout_id>.capture.jsonl`` when present) and preserves all other rollouts written
        by sibling servers/workers. Returns ``False`` if the lock could not be acquired within
        ``_flush_lock_timeout_s``.
        """
        if not dirty_rollouts:
            return True
        path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = path.with_name(f".{path.name}.lock")
        with lock_path.open("a+b") as lock_handle:
            if not _try_flock_within(lock_handle.fileno(), self._flush_lock_timeout_s):
                logger.debug("Skipping context telemetry flush for %s: lock busy", path)
                return False
            try:
                merged_rollouts: dict[str, dict[str, Any]] = {}
                if path.exists():
                    try:
                        existing = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(existing, Mapping) and isinstance(existing.get("rollouts"), Mapping):
                            for rid, rdata in existing["rollouts"].items():
                                if isinstance(rid, str) and isinstance(rdata, dict):
                                    merged_rollouts[rid] = rdata
                    except Exception:
                        pass

                local_rollouts = local_payload.get("rollouts") or {}
                for rid in dirty_rollouts:
                    cap_file = path.parent / f"{rid}.capture.jsonl"
                    if cap_file.exists():
                        rebuilt = _summarize_capture_file(
                            cap_file,
                            rid,
                            compaction_min_tokens=self._compaction_min_tokens,
                            compaction_drop_ratio=self._compaction_drop_ratio,
                        )
                        if rebuilt is not None:
                            merged_rollouts[rid] = rebuilt
                            continue
                    if rid in local_rollouts:
                        existing_rollout = merged_rollouts.get(rid)
                        if existing_rollout is None or int(local_rollouts[rid].get("turn_count") or 0) > int(
                            existing_rollout.get("turn_count") or 0
                        ):
                            merged_rollouts[rid] = local_rollouts[rid]

                merged_payload = _build_summary_from_rollout_dicts(
                    merged_rollouts,
                    compaction_min_tokens=self._compaction_min_tokens,
                    compaction_drop_ratio=self._compaction_drop_ratio,
                )
                self._write_summary_atomic(path, merged_payload)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        return True

    def _snapshot_locked(self) -> dict[str, Any]:
        rollout_dicts = {rid: r.to_dict() for rid, r in sorted(self._rollouts.items())}
        return _build_summary_from_rollout_dicts(
            rollout_dicts,
            compaction_min_tokens=self._compaction_min_tokens,
            compaction_drop_ratio=self._compaction_drop_ratio,
        )

    @staticmethod
    def _write_summary_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        data = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        try:
            tmp_path.write_text(data, encoding="utf-8")
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def _build_summary_from_rollout_dicts(
    rollouts: Mapping[str, Mapping[str, Any]],
    *,
    compaction_min_tokens: int,
    compaction_drop_ratio: float,
) -> dict[str, Any]:
    sorted_rollouts = {rid: dict(r) for rid, r in sorted(rollouts.items())}
    peaks = sorted(
        int(r["peak_input_tokens"])
        for r in sorted_rollouts.values()
        if (r.get("usage_turn_count") or 0) > 0 and r.get("peak_input_tokens") is not None
    )
    total_turns = sum(int(r.get("turn_count") or 0) for r in sorted_rollouts.values())
    total_usage_turns = sum(int(r.get("usage_turn_count") or 0) for r in sorted_rollouts.values())
    total_in = sum(int(r.get("total_input_tokens") or 0) for r in sorted_rollouts.values())
    total_cache_measured_in = sum(
        int(r["cache_measured_input_tokens"])
        if r.get("cache_measured_input_tokens") is not None
        else (int(r.get("total_input_tokens") or 0) if r.get("cache_hit_rate") is not None else 0)
        for r in sorted_rollouts.values()
    )
    total_cached = sum(int(r.get("total_cached_tokens") or 0) for r in sorted_rollouts.values())
    total_out = sum(int(r.get("total_output_tokens") or 0) for r in sorted_rollouts.values())
    total_reasoning = sum(int(r.get("total_reasoning_tokens") or 0) for r in sorted_rollouts.values())
    total_context_drops = sum(int(r.get("context_drop_count") or 0) for r in sorted_rollouts.values())
    rollouts_with_context_drop = sum(1 for r in sorted_rollouts.values() if int(r.get("context_drop_count") or 0) > 0)
    total_tokens_dropped = sum(int(r.get("total_tokens_dropped") or 0) for r in sorted_rollouts.values())
    total_compactions = sum(int(r.get("compaction_count") or 0) for r in sorted_rollouts.values())
    rollouts_with_compaction = sum(1 for r in sorted_rollouts.values() if int(r.get("compaction_count") or 0) > 0)
    total_reclaimed = sum(int(r.get("total_tokens_reclaimed") or 0) for r in sorted_rollouts.values())
    total_ctx_exceeded = sum(int(r.get("context_length_exceeded_count") or 0) for r in sorted_rollouts.values())
    total_model_switches = sum(int(r.get("model_switch_count") or 0) for r in sorted_rollouts.values())
    total_successful_model_switches = sum(
        int(r.get("successful_model_switch_count") or 0) for r in sorted_rollouts.values()
    )
    total_effort_switches = sum(int(r.get("effort_switch_count") or 0) for r in sorted_rollouts.values())
    total_successful_effort_switches = sum(
        int(r.get("successful_effort_switch_count") or 0) for r in sorted_rollouts.values()
    )

    global_by_model: dict[str, BucketStats] = {}
    global_by_effort: dict[str, BucketStats] = {}
    for r in sorted_rollouts.values():
        for model_name, b in (r.get("by_model") or {}).items():
            gb = global_by_model.setdefault(model_name, BucketStats())
            gb.turns += int(b.get("turns") or 0)
            gb.usage_turns += int(b.get("usage_turns") or 0)
            gb.input_tokens += int(b.get("input_tokens") or 0)
            gb.cache_measured_input_tokens += (
                int(b["cache_measured_input_tokens"])
                if b.get("cache_measured_input_tokens") is not None
                else (int(b.get("input_tokens") or 0) if b.get("cache_hit_rate") is not None else 0)
            )
            gb.cached_tokens += int(b.get("cached_tokens") or 0)
            gb.output_tokens += int(b.get("output_tokens") or 0)
            gb.reasoning_tokens += int(b.get("reasoning_tokens") or 0)
            pk = b.get("peak_input_tokens")
            if pk is not None and int(pk) > gb.peak_input_tokens:
                gb.peak_input_tokens = int(pk)
        for effort_name, b in (r.get("by_effort") or {}).items():
            gb = global_by_effort.setdefault(effort_name, BucketStats())
            gb.turns += int(b.get("turns") or 0)
            gb.usage_turns += int(b.get("usage_turns") or 0)
            gb.input_tokens += int(b.get("input_tokens") or 0)
            gb.cache_measured_input_tokens += (
                int(b["cache_measured_input_tokens"])
                if b.get("cache_measured_input_tokens") is not None
                else (int(b.get("input_tokens") or 0) if b.get("cache_hit_rate") is not None else 0)
            )
            gb.cached_tokens += int(b.get("cached_tokens") or 0)
            gb.output_tokens += int(b.get("output_tokens") or 0)
            gb.reasoning_tokens += int(b.get("reasoning_tokens") or 0)
            pk = b.get("peak_input_tokens")
            if pk is not None and int(pk) > gb.peak_input_tokens:
                gb.peak_input_tokens = int(pk)

    by_model_out: dict[str, dict[str, Any]] = {}
    for model_name, gb in global_by_model.items():
        d = gb.to_dict()
        d["turn_share"] = round(gb.turns / total_turns, 4) if total_turns > 0 else None
        d["input_token_share"] = round(gb.input_tokens / total_in, 4) if total_in > 0 else None
        by_model_out[model_name] = d

    by_effort_out: dict[str, dict[str, Any]] = {}
    for effort_name, gb in global_by_effort.items():
        d = gb.to_dict()
        d["turn_share"] = round(gb.turns / total_turns, 4) if total_turns > 0 else None
        d["input_token_share"] = round(gb.input_tokens / total_in, 4) if total_in > 0 else None
        by_effort_out[effort_name] = d

    return {
        "schema_version": 2,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "compaction_min_tokens": compaction_min_tokens,
        "compaction_drop_ratio": compaction_drop_ratio,
        "rollout_count": len(sorted_rollouts),
        "total_turns": total_turns,
        "total_usage_turns": total_usage_turns,
        "total_input_tokens": total_in,
        "total_cache_measured_input_tokens": total_cache_measured_in,
        "total_cached_tokens": total_cached,
        "total_output_tokens": total_out,
        "total_reasoning_tokens": total_reasoning,
        "cache_hit_rate": (round(total_cached / total_cache_measured_in, 4) if total_cache_measured_in > 0 else None),
        "peak_input_tokens_max": peaks[-1] if peaks else None,
        "peak_input_tokens_p50": _percentile(peaks, 50.0) if peaks else None,
        "peak_input_tokens_p95": _percentile(peaks, 95.0) if peaks else None,
        "total_context_drops": total_context_drops,
        "rollouts_with_context_drop": rollouts_with_context_drop,
        "total_tokens_dropped": total_tokens_dropped,
        "total_compactions": total_compactions,
        "rollouts_with_compaction": rollouts_with_compaction,
        "total_tokens_reclaimed": total_reclaimed,
        "total_context_length_exceeded": total_ctx_exceeded,
        "total_model_switches": total_model_switches,
        "total_successful_model_switches": total_successful_model_switches,
        "total_effort_switches": total_effort_switches,
        "total_successful_effort_switches": total_successful_effort_switches,
        "by_model": by_model_out,
        "by_effort": by_effort_out,
        "rollouts": sorted_rollouts,
    }


def _iter_decoded_capture_file(path: Path, rollout_id: str) -> Iterable[Mapping[str, Any]]:
    """Yield decoded capture exchanges from a full or delta ``*.capture.jsonl`` file."""
    reader = CaptureReader(path.parent / BLOB_DIR_NAME / rollout_id)
    with path.open("rb") as handle:
        for raw_line in handle:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                parsed = orjson.loads(raw_line)
                if not isinstance(parsed, dict):
                    continue
                exchange = reader.decode(parsed)
            except (orjson.JSONDecodeError, CaptureDecodeError):
                continue
            if isinstance(exchange, Mapping):
                yield exchange


def _summarize_capture_file(
    path: Path,
    rollout_id: str,
    *,
    compaction_min_tokens: int,
    compaction_drop_ratio: float,
) -> dict[str, Any] | None:
    tracker = ContextTelemetryTracker(
        summary_path=None,
        compaction_min_tokens=compaction_min_tokens,
        compaction_drop_ratio=compaction_drop_ratio,
        emit_logs=False,
    )
    for exchange in _iter_decoded_capture_file(path, rollout_id):
        tracker.record_exchange(rollout_id, exchange)
    snap = tracker.snapshot()
    return snap["rollouts"].get(rollout_id)


def summarize_exchanges(
    rollout_exchanges: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    compaction_min_tokens: int = DEFAULT_COMPACTION_MIN_TOKENS,
    compaction_drop_ratio: float = DEFAULT_COMPACTION_DROP_RATIO,
) -> dict[str, Any]:
    """Compute a telemetry summary offline from an iterable of (rollout_id, exchange) pairs."""
    tracker = ContextTelemetryTracker(
        summary_path=None,
        compaction_min_tokens=compaction_min_tokens,
        compaction_drop_ratio=compaction_drop_ratio,
        emit_logs=False,
    )
    for rollout_id, exchange in rollout_exchanges:
        tracker.record_exchange(rollout_id, exchange)
    return tracker.snapshot()


def summarize_capture_dir(
    capture_dir: str | Path,
    *,
    compaction_min_tokens: int = DEFAULT_COMPACTION_MIN_TOKENS,
    compaction_drop_ratio: float = DEFAULT_COMPACTION_DROP_RATIO,
) -> dict[str, Any]:
    """Aggregate context watermark, compaction, and model/effort switch telemetry from a capture directory."""
    root = Path(capture_dir)
    tracker = ContextTelemetryTracker(
        summary_path=None,
        compaction_min_tokens=compaction_min_tokens,
        compaction_drop_ratio=compaction_drop_ratio,
        emit_logs=False,
    )
    for path in sorted(root.glob("*.capture.jsonl")):
        rollout_id = path.name[: -len(".capture.jsonl")]
        for exchange in _iter_decoded_capture_file(path, rollout_id):
            tracker.record_exchange(rollout_id, exchange)
    return tracker.snapshot()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize NeMo Gym model-call capture context telemetry.")
    parser.add_argument("capture_dir", type=Path, help="Directory containing *.capture.jsonl files.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Optional path to write JSON summary.")
    parser.add_argument("--min-tokens", type=int, default=DEFAULT_COMPACTION_MIN_TOKENS)
    parser.add_argument("--drop-ratio", type=float, default=DEFAULT_COMPACTION_DROP_RATIO)
    args = parser.parse_args()

    summary = summarize_capture_dir(
        args.capture_dir,
        compaction_min_tokens=args.min_tokens,
        compaction_drop_ratio=args.drop_ratio,
    )
    rendered = json.dumps(summary, indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    _main()
