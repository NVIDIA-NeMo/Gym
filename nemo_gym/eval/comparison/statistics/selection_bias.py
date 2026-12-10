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
"""Expected optimism when screening tied candidates by their highest observed mean."""

from collections.abc import Sequence
from functools import lru_cache
from math import exp, expm1, inf, isfinite

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr


DEFAULT_SELECTION_SIMULATION_TRIALS = 100_000


@lru_cache(maxsize=32)
def expected_standard_normal_maximum(candidate_count: int) -> float:
    """Return e(K), the mean largest of K independent standard normal errors.

    The maximum has distribution function F(x) = Phi(x)**K. Integrating its
    positive tail minus its negative tail gives E[max] in standard-error units.
    """
    if not isinstance(candidate_count, int) or isinstance(candidate_count, bool) or candidate_count < 1:
        raise ValueError("The number of screened candidates must be a positive integer.")
    if candidate_count == 1:
        return 0.0

    def tail_difference(x: float) -> float:
        # Use log probabilities to retain the upper tail when Phi(x) rounds to one.
        return -expm1(candidate_count * log_ndtr(x)) - exp(candidate_count * log_ndtr(-x))

    return quad(tail_difference, 0, inf)[0]


def simulate_selection_bias(
    standard_errors: Sequence[float], *, seed: int | None = None, trials: int = DEFAULT_SELECTION_SIMULATION_TRIALS
) -> float:
    """Estimate E[max_i s_i Z_i] in metric units for a highest-mean screen.

    Each s_i is a candidate mean's estimated standard error, held fixed, and
    the Z_i are independent standard normal draws. The model assumes equal
    true means. The average winning error across `trials` independent screens
    estimates the expected bias with Monte Carlo sampling error. Supply `seed`
    to reproduce the draws. Otherwise NumPy initializes the generator from fresh entropy.
    """
    if len(standard_errors) == 0 or any(not isfinite(se) or se < 0 for se in standard_errors):
        raise ValueError("Screened candidate standard errors must be finite and nonnegative.")
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("The simulation trial count must be a positive integer.")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
        raise ValueError("The simulation seed must be a nonnegative integer.")
    if len(standard_errors) == 1:
        return 0.0

    # Stream one candidate at a time. Sorting makes a seeded estimate independent of source order.
    generator = np.random.default_rng(seed)
    maxima = np.full(trials, -np.inf)
    for standard_error in sorted(standard_errors):
        errors = generator.normal(scale=standard_error, size=trials)
        np.maximum(maxima, errors, out=maxima)
    return float(maxima.mean())
