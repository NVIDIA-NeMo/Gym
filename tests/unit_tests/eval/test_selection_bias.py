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

from math import exp, hypot, inf, pi, sqrt

import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri_exp

from nemo_gym.eval.comparison.statistics.selection_bias import expected_selection_bias


@pytest.mark.parametrize(("direction", "sign"), [("maximize", 1), ("minimize", -1)])
@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_two_unequal_standard_errors_match_exact_normal_order_statistic(direction, sign, scale):
    # max(X,Y) = (X+Y+|X-Y|)/2, with (X-Y)/scale normal of variance 3²+4².
    estimate = expected_selection_bias([3 * scale, 4 * scale], direction=direction)
    assert estimate / scale == pytest.approx(sign * 5 / sqrt(2 * pi), abs=1e-11)


@pytest.mark.parametrize(("direction", "sign"), [("maximize", 1), ("minimize", -1)])
@pytest.mark.parametrize(("count", "expected_max"), [(3, 3 / (2 * sqrt(pi))), (5, 1.16296447364052)])
def test_equal_standard_errors_match_standard_normal_extremes(count, expected_max, direction, sign):
    # For five draws the maximum has density 5 φ(x) Φ(x)⁴, whose mean rounds to 1.16 in issue #7398.
    bias = expected_selection_bias([1.0] * count, direction=direction)
    assert bias == pytest.approx(sign * expected_max, abs=1e-11)


@pytest.mark.parametrize("small", [1e-300, 1e-5, 0.2])
def test_three_unequal_standard_errors_resolve_the_narrow_pair(small):
    # For three centered normal errors, E[max] is the sum of the three expected pairwise distances / 4.
    expected = (sqrt(2) * small + 2 * hypot(1, small)) / (2 * sqrt(2 * pi))
    assert expected_selection_bias([small, small, 1.0], direction="maximize") == pytest.approx(expected, abs=1e-11)


@pytest.mark.parametrize(
    ("scales", "expected"),
    [([7.0], 0.0), ([0.0, 0.0], 0.0), ([0.0, 3.0], 3 / sqrt(2 * pi)), ([-0.0, 3.0], 3 / sqrt(2 * pi))],
)
def test_fixed_competitors_and_zero_standard_errors(scales, expected):
    # With one random and one constant-zero error, only the positive half of the normal contributes.
    assert expected_selection_bias(scales, direction="maximize") == pytest.approx(expected, abs=1e-11)


def test_large_imputed_group_matches_its_maximum_quantile():
    # For N imputed errors of SE 2 the maximum is G = 2 Φ⁻¹(exp(-T/N)), where T is Exp(1).
    # Conditional on G=g, the maximum with an independent N(0,20²) has mean g Φ(g/20) + 20 φ(g/20).
    without_runs = 2**64 - 1

    def conditional_mean(t):
        g = 2 * ndtri_exp(-t / without_runs)
        z = g / 20
        return exp(-t) * (g * ndtr(z) + 20 * exp(-z * z / 2) / sqrt(2 * pi))

    expected, _ = quad(conditional_mean, 0, inf, epsabs=1e-12, epsrel=1e-12)
    actual = expected_selection_bias(
        [20.0], direction="maximize", candidates_without_runs=without_runs, imputed_standard_error=2.0
    )
    assert actual == pytest.approx(expected, rel=1e-11)


def test_checkpoint_without_runs_requires_an_imputed_standard_error():
    with pytest.raises(ValueError, match="imputed standard error is required"):
        expected_selection_bias([1.0], direction="maximize", candidates_without_runs=1)
