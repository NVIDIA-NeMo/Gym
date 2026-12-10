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


SELECTION_SIMULATION_SEED = 7398
SELECTION_SIMULATION_TRIALS = 100_000


@lru_cache(maxsize=32)
def expected_standard_normal_maximum(candidate_count: int) -> float:
    """Return e(K), the mean largest of K independent standard normal errors.

    The maximum has distribution function F(x) = Phi(x)**K. Integrating its
    positive tail minus its negative tail gives E[max] in standard-error units.
    Multiply by a common candidate mean's standard error for the upward bias
    in the selected score. A shared baseline leaves selection unchanged.
    See https://github.com/NVIDIA-NeMo/Gym/issues/7398.
    """
    if not isinstance(candidate_count, int) or isinstance(candidate_count, bool) or candidate_count < 1:
        raise ValueError("The number of screened candidates must be a positive integer.")
    if candidate_count == 1:
        return 0.0

    def tail_difference(x: float) -> float:
        # Use log probabilities to retain the upper tail when Phi(x) rounds to one.
        return -expm1(candidate_count * log_ndtr(x)) - exp(candidate_count * log_ndtr(-x))

    return quad(tail_difference, 0, inf)[0]


def simulate_selection_bias(standard_errors: Sequence[float]) -> float:
    """Estimate E[max_i s_i Z_i] in metric units for a highest-mean screen.

    Each s_i is a candidate mean's estimated standard error, held fixed, and
    the Z_i are independent standard normal draws. The model assumes equal
    true means. The average winning error measures expected screening bias
    under these assumptions and includes Monte Carlo sampling error.
    """
    if len(standard_errors) == 0 or any(not isfinite(se) or se < 0 for se in standard_errors):
        raise ValueError("Screened candidate standard errors must be finite and nonnegative.")
    if len(standard_errors) == 1:
        return 0.0

    # Stream one candidate at a time. Sorting keeps the estimate invariant to the order of the sources.
    generator = np.random.Generator(np.random.PCG64(SELECTION_SIMULATION_SEED))
    maxima = np.full(SELECTION_SIMULATION_TRIALS, -np.inf)
    for standard_error in sorted(standard_errors):
        errors = generator.normal(scale=standard_error, size=SELECTION_SIMULATION_TRIALS)
        np.maximum(maxima, errors, out=maxima)
    return float(maxima.mean())
