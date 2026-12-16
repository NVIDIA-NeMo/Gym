# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Procedural 111-term Gym task using Quantum-Harbor's exact analog simulator."""

from __future__ import annotations

import hmac
import math
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from resources_servers.quantum_hamlearn.lab import LabError, score_vector
from resources_servers.quantum_hamlearn.reference.estimator import TIME_US, design, estimate


if TYPE_CHECKING:
    from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.device import PublicAnalogSpec
    from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.engine import AnalogEngine


GROUPS = tuple(f"Q{q}" for q in range(10))
TIMES = (0.10, 0.25, 0.40, 0.50, TIME_US)
ROWS = 36
TICKS_PER_US = 500
PROCEDURE = (
    "H = sum_P omega[P]*P/2, with at most 30 nonzero coefficients in [-0.6,0.6] rad/us. "
    "The old notebook contains errors. Call probe with one or more distinct group names in terms. "
    "For Qq the 36 rows vary target axis A=X,Y,Z (outer), neighbor axis B=X,Y,Z, then signs "
    "(left,right)=(++,+-,-+,--). Prepare site q in the + eigenstate of the next axis after A "
    "in cyclic XYZ order and measure the following axis after evolution. Prepare both adjacent "
    "sites in the indicated B eigenstates, ignoring missing neighbors. All other sites start Z+. "
    "Returned plus_counts are in that order. Estimate each expectation as 2*count/shots_per_row-1. "
    "At short times divide by time_us to estimate the A field plus the signed A-B couplings. "
    "Use the published shots_per_row as shots, and 0.05 to 2.5 us in steps of 0.002. "
    "Each group costs 36 rows and 36*time_us of evolution, independent of shots. Rejected batches cost nothing. "
    "Probe all groups before submit. Supply nonempty estimates by Pauli term name in [-0.75,0.75]. "
    "Omitted terms count as zero. Aim for max absolute error <=0.085 and relative L2 error <=0.12."
)


@cache
def _public_spec() -> PublicAnalogSpec:
    # Read only the released public specification. The fixed hidden fixture is never loaded.
    import qiqcbench
    import yaml
    from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.device import PublicAnalogSpec

    path = Path(qiqcbench.__file__).resolve().parents[2] / "configs/devices/hamlearn_10q_chain_v1.public.yaml"
    return PublicAnalogSpec.model_validate(yaml.safe_load(path.read_text()))


class FullLab:
    """One private noncommuting Hamiltonian, one shot stream and one server-owned evidence ledger."""

    def __init__(self, *, split: str, instance_id: str, key: bytes):
        if (
            len(key) < 32
            or split not in {"train", "eval"}
            or not re.fullmatch("full-[A-Za-z0-9-]{1,123}", instance_id)
        ):
            raise ValueError("Invalid full laboratory key, split or instance ID.")
        root = hmac.digest(key, f"hamlearn-full-v1/{split}/{instance_id}".encode(), "sha256")
        rng = np.random.default_rng(int.from_bytes(root[:16], "big"))
        self._seed = int.from_bytes(root[16:], "big")
        self._spec = _public_spec()
        names = [entry.name for entry in self._spec.terms]
        low, high = (0.16, 0.43) if split == "train" else (0.46, 0.60)
        values = np.zeros(len(names))
        size = int(rng.integers(18, 31))
        values[rng.choice(len(values), size, replace=False)] = rng.choice([-1, 1], size) * rng.uniform(low, high, size)
        self._omega = dict(zip(names, values.tolist(), strict=True))
        stale = values + rng.normal(0, rng.uniform(0.03, 0.10), size=len(names))
        corrupted = rng.choice(len(names), int(rng.integers(12, 32)), replace=False)
        stale[corrupted] = rng.uniform(-0.6, 0.6, size=len(corrupted))
        self._notebook = dict(zip(names, np.round(np.clip(stale, -0.75, 0.75), 3).tolist(), strict=True))
        self._shots = int(rng.choice([768, 1024, 1536, 2048]))
        self._budget = int(rng.integers(216, 261))
        self._engine: AnalogEngine | None = None
        self._ledger: list[tuple[str, int]] = []
        self._answer: dict[str, float] | None = None

    def public(self) -> dict:
        """Publish only the device contract and stale notebook."""
        return {
            "terms": list(self._omega),
            "paulis": [entry.pauli for entry in self._spec.terms],
            "groups": list(GROUPS),
            "stale_notebook": self._notebook.copy(),
            "shots_per_row": self._shots,
            "max_probe_rows": self._spec.max_probe_rows,
            "time_budget_us": self._budget,
            "procedure": PROCEDURE,
            "suggestion": "One probe call covering all ten groups at 0.6 us fits the budget.",
        }

    def _make_engine(self) -> AnalogEngine:
        from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.device import HiddenAnalogConfig, HiddenAnalogTerm
        from qiqcbench.qsim.qtypes.blackbox_analog_dynamics.engine import AnalogEngine

        public = self._spec.model_copy(
            update={
                "num_internal_repetitions": self._shots,
                "nominal_single_probe_noise_1sigma": self._shots**-0.5,
                "total_evolution_time_budget_us": float(self._budget),
            }
        )
        hidden = HiddenAnalogConfig(
            device_id=public.device_id,
            seed=self._seed,
            hamiltonian_terms=[
                HiddenAnalogTerm(pauli=entry.pauli, coefficient=self._omega[entry.name])
                for entry in public.terms
                if self._omega[entry.name]
            ],
        )
        return AnalogEngine(hidden, public, np.random.default_rng(self._seed))

    def _usage(self) -> tuple[int, int]:
        return len(self._ledger) * ROWS, sum(ticks for _, ticks in self._ledger) * ROWS

    def probe(self, *, terms: list[str], time_us: float, shots: int) -> dict:
        """Preflight the whole batch, then simulate each balanced group through Qsim."""
        if self._answer is not None:
            raise LabError("Submission closed this experiment.")
        if (
            not isinstance(terms, list)
            or not 1 <= len(terms) <= len(GROUPS)
            or any(group not in GROUPS for group in terms)
            or len(set(terms)) != len(terms)
        ):
            raise LabError("Choose distinct groups Q0 through Q9.")
        if type(shots) is not int or shots != self._shots:
            raise LabError(f"Use exactly {self._shots} shots per row.")
        if type(time_us) not in (int, float) or not 0.05 <= time_us <= 2.5:
            raise LabError("Choose a time of 0.05 to 2.5 us.")
        ticks = round(time_us * TICKS_PER_US)
        if abs(time_us * TICKS_PER_US - ticks) > 1e-8:
            raise LabError("Choose a multiple of 0.002 us.")
        used, elapsed = self._usage()
        remaining = self._spec.max_probe_rows - used - ROWS * len(terms)
        free = self._budget * TICKS_PER_US - elapsed - ROWS * len(terms) * ticks
        if remaining < 0 or free < 0:
            raise LabError("Requested groups exceed the row or evolution-time budget.")
        from qiqcbench.qsim.core.wire import ProbeRowOp

        if self._engine is None:
            self._engine = self._make_engine()
        rows = design()
        counts = {}
        for group in terms:
            offset = GROUPS.index(group) * ROWS
            batch = [
                ProbeRowOp.model_validate({**row, "evolve_time_us": ticks / TICKS_PER_US})
                for row in rows[offset : offset + ROWS]
            ]
            result = self._engine.run_probe_batch(batch)
            if len(result.rows) != ROWS or any(row.status != "accepted" for row in result.rows):
                raise RuntimeError("Qsim rejected a validated probe.")
            counts[group] = [row.raw_pauli_outcomes.count(1) for row in result.rows]
            self._ledger.append((group, ticks))
        return {
            "plus_counts": counts,
            "shots_per_row": self._shots,
            "time_us": ticks / TICKS_PER_US,
            "remaining_rows": remaining,
            "remaining_time_us": free / TICKS_PER_US,
        }

    def run_design(self, *, time_us: float) -> dict:
        """Execute the chosen duration once. Fit only the publicly returned measurements."""
        if time_us not in TIMES:
            raise LabError(f"Choose one duration from {TIMES}.")
        info = self.public()
        shots = info["shots_per_row"]
        measured = self.probe(terms=info["groups"], time_us=time_us, shots=shots)
        means = [2 * count / shots - 1 for group in info["groups"] for count in measured["plus_counts"][group]]
        values, _ = estimate(info["paulis"], means, shots, time_us=time_us)
        return self.submit(estimates=dict(zip(info["terms"], values, strict=True)))

    def submit(self, *, estimates: dict[str, float]) -> dict:
        """Require every group before the one allowed submission."""
        if self._answer is not None:
            raise LabError("Submission closed this experiment.")
        if {group for group, _ in self._ledger} != set(GROUPS):
            raise LabError("Probe all ten groups before submitting.")
        if not isinstance(estimates, dict) or not estimates or not estimates.keys() <= self._omega.keys():
            raise LabError("Use a nonempty map of published Pauli term names to coefficients.")
        if any(type(value) not in (int, float) or not -0.75 <= value <= 0.75 for value in estimates.values()):
            raise LabError("Coefficients must be finite numbers in [-0.75,0.75].")
        self._answer = estimates.copy()
        return {"submitted": True}

    def verify(self) -> dict:
        """Check Qsim's private record against the ledger before grading the entire vector."""
        used, elapsed = self._usage()
        duration = elapsed / TICKS_PER_US
        if self._engine is not None:
            evidence = self._engine.evidence
            if (
                evidence.accepted_row_count != used
                or evidence.rejected_rows
                or not math.isclose(evidence.budget_used_us, duration, abs_tol=1e-8)
                or used > self._spec.max_probe_rows
                or duration > self._budget
            ):
                raise RuntimeError("Qsim and the budget ledger disagree.")
            rows = design()
            for i, record in enumerate(evidence.accepted_rows):
                group, ticks = self._ledger[i // ROWS]
                expected = rows[GROUPS.index(group) * ROWS + i % ROWS]
                if (
                    record["initial_state"] != expected["initial_state"]
                    or record["observable_pauli"] != expected["observable_pauli"]
                    or record["evolve_time_us"] != ticks / TICKS_PER_US
                    or len(record["raw_pauli_outcomes"]) != self._shots
                    or not set(record["raw_pauli_outcomes"]) <= {-1, 1}
                ):
                    raise RuntimeError("Qsim measurement evidence is inconsistent.")
        usage = {"shots_used": used * self._shots, "probes": used, "time_used_us": duration}
        if self._answer is None:
            return dict(usage, reward=0.0, passed=False, relative_l2=None, linf=None, status="no_submission")
        if self._engine is None or {group for group, _ in self._ledger} != set(GROUPS):
            raise RuntimeError("Missing Qsim evidence.")
        return {**usage, **score_vector(self._omega, self._answer)}
