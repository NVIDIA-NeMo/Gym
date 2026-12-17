# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caller-owned process execution for the severe text looping assessment."""

import asyncio
import logging
import multiprocessing
import time
from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from math import ceil
from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, ValidationError

from nemo_gym.agents.agent_outcome import AGENT_OUTCOME_METADATA_KEY, AgentOutcome
from nemo_gym.core.failure_kinds import (
    MODEL_CONTEXT_LIMIT,
    MODEL_OUTPUT_LIMIT,
    MODEL_REQUEST_ERROR,
    MODEL_REQUEST_REJECTED,
)
from nemo_gym.core.outcome_policy import is_policy_counted_zero
from nemo_gym.metrics.looping import (
    LOOPING_EXCLUDED_KEY,
    LOOPING_STOP_KEY,
    LoopingLimits,
    assess_text,
    collect_response_text,
)


logger = logging.getLogger(__name__)

DEFAULT_LOOPING_WORKERS = 4
LOOPING_TIMEOUT_RATE_LIMIT = 0.01
_QUEUE_WAIT_BUCKETS_MS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 20000, 30000, 60000)
_AssessmentOutcome = Literal[
    "assessed", "queue_timeout", "execution_timeout", "input_unavailable", "search_budget", "worker_error"
]


class LoopingAssessmentConfig(BaseModel):
    """Options for severe repetition assessment."""

    assess_looping: bool = Field(
        default=False,
        description="Check returned assistant and reasoning text for severe repetition; disabled by default.",
    )
    looping_workers: PositiveInt = Field(
        default=DEFAULT_LOOPING_WORKERS, description="CPU processes for looping assessment in this collection."
    )


@dataclass
class LoopingAssessmentStats:
    """Counts and mergeable queue waits for completed assessment attempts."""

    outcomes: Counter[_AssessmentOutcome] = field(default_factory=Counter)
    queue_wait_buckets: list[int] = field(default_factory=lambda: [0] * (len(_QUEUE_WAIT_BUCKETS_MS) + 1))
    max_queue_wait_ms: float = 0.0

    def record(self, outcome: _AssessmentOutcome, *, queue_wait_ms: float) -> None:
        """Record an assessment result and time spent waiting for a worker slot."""
        self.outcomes[outcome] += 1
        self.queue_wait_buckets[bisect_left(_QUEUE_WAIT_BUCKETS_MS, queue_wait_ms)] += 1
        self.max_queue_wait_ms = max(self.max_queue_wait_ms, queue_wait_ms)

    def merge(self, other: "LoopingAssessmentStats") -> None:
        """Combine disjoint assessment counts and waits before computing rates or percentiles."""
        self.outcomes.update(other.outcomes)
        for index, count in enumerate(other.queue_wait_buckets):
            self.queue_wait_buckets[index] += count
        self.max_queue_wait_ms = max(self.max_queue_wait_ms, other.max_queue_wait_ms)

    def metrics(self) -> dict[str, int | float]:
        """Return worker diagnostics for attempted assessments, separate from saved rollout metrics."""
        attempted = self.outcomes.total()
        timeouts = self.outcomes["queue_timeout"] + self.outcomes["execution_timeout"]
        metrics: dict[str, int | float] = {
            "looping/attempted_total": attempted,
            "looping/assessed_total": self.outcomes["assessed"],
            "looping/queue_timeout_total": self.outcomes["queue_timeout"],
            "looping/execution_timeout_total": self.outcomes["execution_timeout"],
            "looping/input_unavailable_total": self.outcomes["input_unavailable"],
            "looping/search_budget_total": self.outcomes["search_budget"],
            "looping/worker_error_total": self.outcomes["worker_error"],
        }
        if attempted:
            timeout_rate = timeouts / attempted
            metrics.update(
                {
                    "looping/coverage": self.outcomes["assessed"] / attempted,
                    "looping/timeout_rate": timeout_rate,
                    "looping/timeout_budget_exceeded": int(timeout_rate > LOOPING_TIMEOUT_RATE_LIMIT),
                    "looping/p95_queue_wait_ms": self._p95_queue_wait_ms(attempted),
                }
            )
        return metrics

    def summary(self) -> str:
        """Format the same counts and timeout status for a progress log."""
        metrics = self.metrics()
        attempted = metrics["looping/attempted_total"]
        if not attempted:
            return "Looping assessment has no completed attempts."
        status = "degraded" if metrics["looping/timeout_budget_exceeded"] else "ok"
        return (
            f"Looping assessment {status} | {metrics['looping/assessed_total']}/{attempted} assessed "
            f"({metrics['looping/coverage']:.2%}) | timeouts {metrics['looping/timeout_rate']:.2%} "
            f"({self.outcomes['queue_timeout']} queue, {self.outcomes['execution_timeout']} execution) | "
            f"{self.outcomes['input_unavailable']} input unavailable, {self.outcomes['search_budget']} search budget, "
            f"{self.outcomes['worker_error']} worker errors | p95 queue wait ≤ "
            f"{metrics['looping/p95_queue_wait_ms']:.0f} ms"
        )

    def _p95_queue_wait_ms(self, attempted: int) -> float:
        remaining = ceil(0.95 * attempted)
        for bound, count in zip(_QUEUE_WAIT_BUCKETS_MS, self.queue_wait_buckets):
            remaining -= count
            if remaining <= 0:
                return min(bound, self.max_queue_wait_ms)
        return self.max_queue_wait_ms


class LoopingAssessor:
    """One persistent spawned pool with at most max_workers submitted jobs.

    Reserve capacity before preparing text. Caller timeout/cancellation leaves that slot
    reserved until the underlying future finishes; no inline CPU fallback is used.
    Work/size limits bound normal jobs; this adapter does not supervise individual OS processes.
    Awaiting a label remains a dependency of the caller's rollout completion.
    """

    def __init__(
        self,
        max_workers: int = DEFAULT_LOOPING_WORKERS,
        *,
        limits: LoopingLimits = LoopingLimits(),
        timeout_s: float = 30,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be greater than 0")
        self._limits = limits
        self._timeout_s = timeout_s
        self._max_workers = max_workers
        self._capacity = asyncio.Semaphore(max_workers)
        self._pool: ProcessPoolExecutor | None = None
        self._closed = False
        self.stats = LoopingAssessmentStats()

    async def assess_record(self, record: Mapping[str, object]) -> dict[str, object]:
        """Return the fields to save with a rollout before its response is stripped for aggregation."""
        if record.get(LOOPING_EXCLUDED_KEY) or is_policy_counted_zero(record):
            return {"is_looping": None, LOOPING_EXCLUDED_KEY: True}
        response = record.get("response")
        if not isinstance(response, Mapping):
            return {"is_looping": None, LOOPING_STOP_KEY: "other"}
        metadata = response.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        kind = None
        raw_outcome = metadata.get(AGENT_OUTCOME_METADATA_KEY)
        if isinstance(raw_outcome, str):
            try:
                kind = AgentOutcome.model_validate_json(raw_outcome).failure_kind
            except ValidationError:
                pass

        # A context limit can end a real generation. Exclude only rejections without a generation.
        metrics = response.get("metrics")
        if (
            kind in (MODEL_REQUEST_ERROR, MODEL_REQUEST_REJECTED)
            or (kind == MODEL_CONTEXT_LIMIT and not response.get("output"))
            or (isinstance(metrics, Mapping) and isinstance(metrics.get("provider_http_refusal"), Mapping))
            or metadata.get("ng_no_generation") in (True, "true")
            or metadata.get("nemo_gym_context_window_exceeded") in (True, "true")
            or metadata.get("nemo_gym_request_refusal_reason")
            in ("context_length_exceeded", "invalid_output_token_parameter")
        ):
            return {"is_looping": None, LOOPING_EXCLUDED_KEY: True}

        status = response.get("status")
        details = response.get("incomplete_details")
        stop = "other"
        if status == "completed" and not details:
            stop = "completed"
        elif kind == MODEL_OUTPUT_LIMIT or (
            kind is None
            and status in (None, "incomplete")
            and isinstance(details, Mapping)
            and details.get("reason") in ("length", "max_tokens", "max_output_tokens")
        ):
            stop = "output_limit"
            # An explicit null means the original text was lost. Do not assess the verifier's substitute.
            response = record.get("cutoff_diagnostic_response", response)
        label = await self.assess(response if isinstance(response, Mapping) else None)
        return {"is_looping": label, LOOPING_STOP_KEY: stop}

    async def assess(self, response: Mapping[str, object] | None) -> bool | None:
        """Return whether episode text has severe repetition, or None when assessment cannot finish."""
        if response is None:
            return None
        pool = None
        started = time.monotonic()
        acquired_at = None
        deadline = asyncio.timeout(self._timeout_s)

        def record(outcome: _AssessmentOutcome) -> None:
            end = acquired_at if acquired_at is not None else time.monotonic()
            self.stats.record(outcome, queue_wait_ms=(end - started) * 1000)

        try:
            async with deadline:
                await self._capacity.acquire()
                acquired_at = time.monotonic()
                submitted = False
                try:
                    if self._closed:
                        record("worker_error")
                        return None
                    chunks = collect_response_text(response, self._limits)
                    if chunks is None or not any(chunk.strip() for chunk in chunks):
                        record("input_unavailable")
                        return None
                    if self._pool is None:
                        self._pool = ProcessPoolExecutor(
                            max_workers=self._max_workers, mp_context=multiprocessing.get_context("spawn")
                        )
                    pool = self._pool
                    future = pool.submit(assess_text, chunks, self._limits)
                    loop = asyncio.get_running_loop()

                    def release(_):
                        if not loop.is_closed():
                            loop.call_soon_threadsafe(self._capacity.release)

                    future.add_done_callback(release)
                    submitted = True
                    wrapped = asyncio.wrap_future(future)

                    def consume_exception(done: asyncio.Future) -> None:
                        if not done.cancelled():
                            done.exception()

                    wrapped.add_done_callback(consume_exception)
                    label = await asyncio.shield(wrapped)
                    record("search_budget" if label is None else "assessed")
                    return label
                finally:
                    if not submitted:
                        self._capacity.release()
        except Exception as error:
            if isinstance(error, TimeoutError) and deadline.expired():
                record("queue_timeout" if acquired_at is None else "execution_timeout")
                return None
            record("worker_error")
            if isinstance(error, BrokenProcessPool) and pool is not None and self._pool is pool:
                self._pool = None
                pool.shutdown(wait=False, cancel_futures=True)
            logger.warning("Severe text looping assessment unavailable.", exc_info=True)
            return None

    def close(self) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
