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
"""Estimate the signed selection bias of a checkpoint chosen by its observed score."""

from collections import Counter
from collections.abc import Sequence
from math import exp, expm1, isfinite, log, sqrt
from typing import Literal

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr


def expected_selection_bias(
    standard_errors: Sequence[float],
    *,
    direction: Literal["maximize", "minimize"],
    candidates_without_runs: int = 0,
    imputed_standard_error: float | None = None,
) -> float | None:
    """Integrate the expected signed error of the checkpoint selected by this metric.

    Under equal true scores, independent checkpoint errors are s_i Z_i, with estimated
    standard errors s_i held fixed and standard normal Z_i. Their maximum M has CDF
    F(x) = product_i Φ(x/s_i). Its expectation is the integral from zero to infinity of
    1 - F(x) - F(-x). Each draw contributes +1 for every positive threshold x below M
    and -1 for every x with M ≤ -x, so integrating the average contribution
    P(M > x) - P(M ≤ -x) recovers the mean. By symmetry the expected minimum is its
    negative. Both use the selection metric's units. Return None if the result exceeds
    the finite float range. A zero SE is a constant zero error.

    Each additional checkpoint without runs contributes the same imputed SE to the product.
    """
    if len(standard_errors) + candidates_without_runs == 1:
        return 0.0
    # In log probabilities, a group of n equal SEs needs one CDF multiplied by n.
    counts = Counter(standard_errors)
    if candidates_without_runs:
        if imputed_standard_error is None:
            raise ValueError("An imputed standard error is required for checkpoints without runs.")
        counts[imputed_standard_error] += candidates_without_runs
    scale = max(counts)
    if scale == 0:
        return 0.0

    # Work in units of the largest SE. Both signed zeros represent a constant zero error:
    # at a positive threshold their standardized distance is +∞, giving CDF factors one and zero.
    scales = np.abs(np.asarray(list(counts), dtype=float)) / scale
    multiplicities = np.asarray(list(counts.values()), dtype=float)

    def tail_area(log_x: float) -> float:
        x = exp(log_x)
        z = x / scales
        above = -expm1(multiplicities @ log_ndtr(z))
        below = exp(multiplicities @ log_ndtr(-z))
        return x * (above - below)

    # Integrate in log(x) so narrow transitions from smaller SEs are sampled too. Below ε
    # the discarded area is at most ε; above the limit even K standard-normal tails sum to < ε area.
    epsilon = np.finfo(float).eps
    upper = sqrt(2 * log(sum(counts.values()) / epsilon))
    with np.errstate(divide="ignore", over="ignore"):
        area, _ = quad(tail_area, log(epsilon), log(upper), epsabs=1e-11, epsrel=1e-11)
    bias = scale * area
    if not isfinite(bias):
        return None
    return bias if direction == "maximize" else -bias
