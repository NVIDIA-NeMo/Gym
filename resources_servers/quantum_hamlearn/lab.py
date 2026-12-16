# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shot-limited identification of commuting Pauli chains with ideal echo controls."""

import hashlib
import hmac
import json
import math
import os
import re
from dataclasses import dataclass

import numpy as np


class LabError(ValueError):
    """A correctable action error, safe to show to the agent."""


def deployment_key() -> bytes:
    key = os.environ.get("QUANTUM_HAMLEARN_KEY", "").encode()
    if len(key) < 32:
        raise RuntimeError("Set QUANTUM_HAMLEARN_KEY to a private deployment secret of at least 32 bytes.")
    return key


def public_sha256(public: dict) -> str:
    return hashlib.sha256(json.dumps(public, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Measurement:
    term: str
    ticks: int
    shots: int
    plus: int


class Lab:
    """Each session owns its answer, observation stream and integer budget ledger."""

    def __init__(self, *, split: str, instance_id: str, key: bytes):
        if len(key) < 32 or split not in {"train", "eval"} or not re.fullmatch("[A-Za-z0-9-]{1,128}", instance_id):
            raise ValueError("Invalid deployment key, split or instance ID.")
        root = hmac.digest(key, f"hamlearn-v1/{split}/{instance_id}".encode(), "sha256")
        rng = np.random.default_rng(int.from_bytes(root[:16], "big"))
        self._noise = np.random.default_rng(int.from_bytes(root[16:], "big"))
        sites = [f"{rng.choice(list('XYZ'))}{i}" for i in range(10)]
        self._terms = sites + [a + b for a, b in zip(sites, sites[1:])]
        # Eval shifts the Hamiltonian itself. No nonzero magnitude belongs to both splits.
        low, high = (0.16, 0.43) if split == "train" else (0.46, 0.65)
        values = rng.choice([-1, 1], size=19) * rng.uniform(low, high, size=19)
        values[rng.choice(19, size=int(rng.integers(4, 10)), replace=False)] = 0
        self._omega = dict(zip(self._terms, values.tolist(), strict=True))
        # A past calibration may have flipped signs, vanished terms and spurious entries.
        stale = values + rng.normal(0, rng.uniform(0.02, 0.09), size=19)
        idx = rng.choice(19, size=int(rng.integers(3, 9)), replace=False)
        stale[idx] = rng.uniform(-0.55, 0.55, size=len(idx))
        self._notebook = dict(zip(self._terms, np.round(np.clip(stale, -0.75, 0.75), 3).tolist(), strict=True))
        self._visibility = round(float(rng.uniform(0.88, 0.99)), 3)
        self._t2 = round(float(rng.uniform(3.0, 12.0)), 2)
        self._shots = int(rng.integers(20, 49)) * 1024
        self._ticks = self._shots * int(rng.integers(26, 73))
        self._records: list[Measurement] = []
        self._answer: dict[str, float] | None = None

    def public(self) -> dict:
        """The only device information the task generator may put in a row."""
        return {
            "terms": self._terms.copy(),
            "stale_notebook": self._notebook.copy(),
            "visibility": self._visibility,
            "T2_us": self._t2,
            "shot_budget": self._shots,
            "time_budget_us": self._ticks / 20,
        }

    def _usage(self) -> tuple[int, int]:
        return sum(m.shots for m in self._records), sum(m.shots * m.ticks for m in self._records)

    def _open(self) -> None:
        if self._answer is not None:
            raise LabError("A submission has already closed this experiment.")

    def probe(self, *, terms: list[str], time_us: float, shots: int) -> dict:
        """Count +1 outcomes after term-selective echo and quadrature readout."""
        self._open()
        if (
            not isinstance(terms, list)
            or not 1 <= len(terms) <= len(self._terms)
            or any(not isinstance(x, str) or x not in self._omega for x in terms)
            or len(set(terms)) != len(terms)
        ):
            raise LabError("Choose 1 to 19 distinct term names from the device.")
        if type(shots) is not int or not 16 <= shots <= 4096:
            raise LabError("shots must be an integer from 16 through 4096 per term.")
        if type(time_us) not in (int, float) or not 0.05 <= time_us <= 6:
            raise LabError("time_us must be between 0.05 and 6.")
        ticks = round(20 * time_us)
        if abs(ticks - 20 * time_us) > 1e-8:
            raise LabError("Choose a multiple of 0.05 microseconds.")
        used, elapsed = self._usage()
        remaining = self._shots - used - shots * len(terms)
        free_ticks = self._ticks - elapsed - shots * len(terms) * ticks
        if remaining < 0 or free_ticks < 0:
            raise LabError(
                f"Batch rejected. Remaining shots={self._shots - used}, time_us={(self._ticks - elapsed) / 20}."
            )
        t = ticks / 20
        contrast = self._visibility * math.exp(-t / self._t2)
        records = []
        for term in terms:
            probability = (1 + contrast * math.sin(t * self._omega[term])) / 2
            plus = int(self._noise.binomial(shots, probability))
            records.append(Measurement(term, ticks, shots, plus))
        self._records.extend(records)
        return {
            "plus_counts": {r.term: r.plus for r in records},
            "shots_per_term": shots,
            "time_us": t,
            "contrast": round(contrast, 8),
            "remaining_shots": remaining,
            "remaining_time_us": free_ticks / 20,
        }

    def submit(self, *, estimates: dict[str, float]) -> dict:
        self._open()
        if not self._records:
            raise LabError("Acquire experimental evidence before submitting.")
        measured = {r.term for r in self._records}
        if not isinstance(estimates, dict) or not estimates or not estimates.keys() <= measured:
            raise LabError("Submit at least one measured term and only terms you probed.")
        if any(type(v) not in (int, float) or not -0.75 <= v <= 0.75 for v in estimates.values()):
            raise LabError("All estimates must be finite numbers in [-0.75, 0.75].")
        self._answer = estimates.copy()
        return {"submitted": True}

    def verify(self) -> dict:
        """Recompute both budgets from server-owned records, then score the entire vector."""
        shots, ticks = self._usage()
        if shots > self._shots or ticks > self._ticks or any(not 0 <= m.plus <= m.shots for m in self._records):
            raise RuntimeError("Inconsistent measurement ledger.")
        result = dict(shots_used=shots, probes=len(self._records), time_used_us=ticks / 20)
        if self._answer is None:
            return dict(result, reward=0.0, passed=False, relative_l2=None, linf=None, status="no_submission")
        if not self._answer.keys() <= {m.term for m in self._records}:
            raise RuntimeError("Missing experimental evidence.")
        return {**result, **score_vector(self._omega, self._answer)}


def score_vector(truth: dict[str, float], estimates: dict[str, float]) -> dict:
    """Score all coordinates, including measured and unmeasured zeros."""
    errors = [abs(estimates.get(k, 0) - v) for k, v in truth.items()]
    linf = max(errors)
    relative = math.hypot(*errors) / math.hypot(*truth.values())
    passed = relative <= 0.12 and linf <= 0.085
    # The worse normalized error sets the reward; the pass boundary is exactly 0.5.
    reward = 1 / (1 + max(relative / 0.12, linf / 0.085))
    return dict(
        reward=reward, passed=passed, relative_l2=relative, linf=linf, status="passed" if passed else "science_failure"
    )
