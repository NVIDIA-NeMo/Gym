# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""First-complete selection and independent judge recovery, with crash-safe journals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from .core import PHASES, Dataset, digest, judge, read, undelivered, unscored, write
from .transport import RetryableTransportError, verified_response


def cell_path(directory: Path, identifier: str, repeat_index: int = 0) -> Path:
    """Keep the original journal name for repeat zero and isolate every later repeat."""
    identity = identifier if repeat_index == 0 else {"item_id": identifier, "repeat_index": repeat_index}
    return directory / "cells" / (judge.sha(identity) + ".json")


async def run_cell(
    dataset: Dataset,
    identifier: str,
    *,
    directory: Path,
    settings: dict,
    generate: Callable[[dict, int, int, str, int], Awaitable[dict]],
    verify: Callable[..., Awaitable[dict]],
    repeat_index: int = 0,
    resume: bool = False,
    validate_only: bool = False,
) -> dict | None:
    """Validate saved state before resuming; validation never creates or dispatches work."""
    if type(repeat_index) is not int or repeat_index < 0:
        raise ValueError("repeat_index must be a nonnegative integer")
    # Preserve the adaptive schedule, including its first three same-seed budget increases.
    phases = tuple((seed + 100 * repeat_index, cap) for seed, cap in PHASES)
    fingerprint = judge.sha(
        {
            "dataset": dataset.report,
            "settings": settings,
            "policy": judge.VERSION,
            "phases": phases,
        }
    )
    path = cell_path(directory, identifier, repeat_index)
    if path.exists():
        if not resume:
            raise ValueError("Existing journal requires explicit resume")
        state = read(path)
        if state["item_id"] != identifier or state["fingerprint"] != fingerprint:
            raise ValueError("Resume configuration fingerprint mismatch")
    else:
        if validate_only:
            return None
        state = {"item_id": identifier, "fingerprint": fingerprint, "attempts": []}
        write(path, state)
    for attempt in [*state.get("transport_failures", []), *state["attempts"]]:
        if attempt["status"] == "started":
            raise ValueError("Ambiguous in-flight generation; reconcile receipt before resume")
        if "receipt_path" in attempt:
            receipt = read(Path(attempt["receipt_path"]))
            if digest(Path(attempt["receipt_path"])) != attempt["receipt_sha256"]:
                raise ValueError("Saved generation transport receipt changed")
            if receipt["status"] == "started":
                raise ValueError("Ambiguous in-flight generation receipt; reconcile receipt before resume")
            if judge.sha(receipt["request_body"]) != receipt["request_sha256"]:
                raise ValueError("Saved generation request binding changed")
            if any(receipt["request_body"].get(key) != value for key, value in dataset.request(identifier).items()):
                raise ValueError("Saved generation input differs from frozen task")
            for raw in receipt["raw_attempts"]:
                if digest(Path(raw["path"])) != raw["sha256"]:
                    raise ValueError("Raw transport binding changed")
            if receipt["status"] == "generated":
                verified_response(receipt)
            elif receipt.get("dispatch_status") == "unknown":
                raise ValueError("Ambiguous upstream dispatch; reconcile saved transport before resuming")
            if attempt.get("dispatch_status") != receipt.get("dispatch_status"):
                raise ValueError("Saved generation dispatch status changed")
    if "selected" in state:
        if judge.sha(state["selected"]) != state["selected_sha256"]:
            raise ValueError("Saved selected response changed")
        if (
            "receipt_path" in state["selected"]
            and digest(Path(state["selected"]["receipt_path"])) != state["selected"]["receipt_sha256"]
        ):
            raise ValueError("Saved selected transport receipt changed")
    if "result" in state and judge.sha(state["result"]) != state["result_sha256"]:
        raise ValueError("Saved result changed")
    if state.get("result", {}).get("scoring_status") == "scored":
        if "selected" not in state:
            # An undelivered task was never judged: derive its failure again instead of validating a judge cache.
            answered = all(attempt.get("model_responded") for attempt in state["attempts"])
            if not answered or state["result"] != undelivered(identifier, dataset.criteria[identifier]):
                raise ValueError("Saved undelivered result differs from its journal")
            return state["result"]
        result = await verify(state["selected"], dataset.criteria[identifier], cached_only=True)
        # HTTP verification creates fresh invocation observations even when the grade is cached.
        if {k: v for k, v in result.items() if k != "ng_verifier_invocations"} != {
            k: v for k, v in state["result"].items() if k != "ng_verifier_invocations"
        }:
            raise ValueError("Saved result differs from validated cached judge result")
        return state["result"]
    if validate_only:
        if "selected" in state:
            await verify(state["selected"], dataset.criteria[identifier], validate_only=True)
        return None
    for stage, (seed, cap) in enumerate(phases):
        if "selected" in state:
            break
        if stage < len(state["attempts"]):
            attempt = state["attempts"][stage]
            if attempt["status"] == "started":
                raise ValueError("Ambiguous in-flight generation; reconcile receipt before resume")
            if attempt.get("dispatch_status") == "not_dispatched":
                state.setdefault("transport_failures", []).append(attempt)
            elif attempt.get("terminal"):
                break
            else:
                continue
        identity = {"fingerprint": fingerprint, "item_id": identifier, "stage": stage}
        if state.get("transport_failures"):
            identity["transport_retry"] = len(state["transport_failures"])
        receipt_id = judge.sha(identity)
        started = {"status": "started", "seed": seed, "cap": cap, "receipt_id": receipt_id}
        if stage < len(state["attempts"]):
            state["attempts"][stage] = started
        else:
            state["attempts"].append(started)
        write(path, state)
        row = dataset.prepared_row(identifier)
        # Connection recovery repeats the schedule phase but must own a separate Gym capture.
        attempt_index = stage + len(state.get("transport_failures", []))
        attempt = await generate(row, seed, cap, receipt_id, attempt_index)
        state["attempts"][stage].update(attempt, status="settled")
        if attempt.get("complete"):
            state["selected"] = attempt
            state["selected_sha256"] = judge.sha(attempt)
        write(path, state)
        if attempt.get("dispatch_status") == "not_dispatched":
            raise RetryableTransportError("Policy connection failed before dispatch; explicitly resume the same phase")
        if attempt.get("dispatch_status") == "unknown":
            raise ValueError("Ambiguous upstream dispatch; reconcile saved transport before resuming")
        if attempt.get("terminal"):
            break
    if "selected" not in state:
        if all(attempt.get("model_responded") for attempt in state["attempts"]):
            # The model answered every scheduled attempt and completed none: it failed the task.
            result = undelivered(identifier, dataset.criteria[identifier])
        else:
            # A provider error, a transport error or the context window took an attempt away from the model.
            result = unscored(identifier, "incomplete_delivery_budget_exhausted")
    else:
        selected = state["selected"]
        if judge.sha(selected) != state["selected_sha256"]:
            raise ValueError("Saved selected response changed")
        # Judge failures cannot re-enter the generation branch.
        result = await verify(selected, dataset.criteria[identifier])
    state["result"] = result
    state["result_sha256"] = judge.sha(result)
    write(path, state)
    return result
