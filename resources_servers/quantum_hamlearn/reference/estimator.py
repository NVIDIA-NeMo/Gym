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
"""Fixed-design Hamiltonian estimator. Its inputs are the public dictionary and observed shot means."""

from functools import reduce
from itertools import product

import numpy as np


TIME_US = 0.6
AXES = "XYZ"
PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def design() -> list[dict[str, object]]:
    """Balance signs on both neighbors to separate edge couplings from one-site fields."""
    rows = []
    for q, axis, neighbor, left, right in product(range(10), range(3), "xyz", "+-", "+-"):
        labels = ["z+"] * 10
        labels[q] = AXES[(axis + 1) % 3].lower() + "+"
        if q > 0:
            labels[q - 1] = neighbor + left
        if q < 9:
            labels[q + 1] = neighbor + right
        observable = "I" * q + AXES[(axis + 2) % 3] + "I" * (9 - q)
        rows.append({"initial_state": labels, "evolve_time_us": TIME_US, "observable_pauli": observable})
    return rows


def estimate(
    terms: list[str], means: list[float], shots: int, *, time_us: float = TIME_US
) -> tuple[list[float], list[float]]:
    """Fit all 111 coefficients using nonlinear corrections in five-site neighborhoods."""
    kets = {axis.lower() + sign: np.linalg.eigh(PAULI[axis])[1][:, i] for axis in AXES for i, sign in enumerate("-+")}
    rows = design()
    jacobian = np.zeros((len(rows), len(terms)))
    windows = []
    for q in range(10):
        # Nearest-neighbor dynamics propagate to the third neighbor at order t^3 or higher.
        low, high = max(0, q - 2), min(10, q + 3)
        indices = [j for j, p in enumerate(terms) if set(p[:low] + p[high:]) <= {"I"}]
        operators = [reduce(np.kron, [PAULI[c] for c in terms[j][low:high]]) for j in indices]
        group = slice(36 * q, 36 * (q + 1))
        prepared, observables = [], []
        for row in rows[group]:
            prepared.append(reduce(np.kron, [kets[c] for c in row["initial_state"][low:high]]))
            observables.append(reduce(np.kron, [PAULI[c] for c in row["observable_pauli"][low:high]]))
        states = np.stack(prepared, axis=1)
        obs = np.stack(observables)
        # d <O> / d omega at zero = t Im <psi| O P |psi>. Columns are orthogonal by design.
        bras = np.einsum("nij,jn->ni", obs, states).conj()
        for j, operator in zip(indices, operators, strict=True):
            jacobian[group, j] = time_us * np.einsum("ni,in->n", bras, operator @ states).imag
        windows.append((group, indices, np.stack(operators), states, obs))
    norm2 = np.sum(jacobian**2, axis=0)
    sigma = 1 / np.sqrt(norm2 * shots)
    inverse = jacobian.T / norm2[:, None]
    omega = inverse @ means
    predicted = np.zeros(len(rows))
    for _ in range(5):
        for group, indices, operators, states, obs in windows:
            matrix = np.einsum("k,kij->ij", omega[indices], operators)
            values, vectors = np.linalg.eigh(matrix)
            evolved = (vectors * np.exp(-0.5j * time_us * values)) @ (vectors.conj().T @ states)
            predicted[group] = np.einsum("in,nij,jn->n", evolved.conj(), obs, evolved).real
        omega = np.clip(omega + inverse @ (means - predicted), -0.6, 0.6)
    omega[np.abs(omega) < 2.6 * sigma] = 0
    return omega.tolist(), sigma.tolist()
