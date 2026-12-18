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
"""Latency accounting behind the dispatch budget."""

from nemo_gym.rollouts.rollout_collection import NG_ELAPSED_KEY, observed_elapsed
from nemo_gym.rollouts.rollout_perf import DispatchLatencyTracker


def _tracker(*durations):
    t = DispatchLatencyTracker()
    for d in durations:
        t.record(d)
    return t


class TestQuantiles:
    def test_median_of_odd_sample(self):
        assert _tracker(10, 20, 30, 40, 50).quantile(0.5) == 30

    def test_no_samples_yields_none(self):
        assert DispatchLatencyTracker().quantile(0.5) is None

    def test_non_positive_durations_are_ignored(self):
        t = _tracker(10, 0, -5, 20)
        assert t.quantile(0.5) == 15

    def test_recording_order_does_not_matter(self):
        t = _tracker(50, 10, 40, 20, 30)
        assert (t.quantile(0.5), t.quantile(0.75)) == (30, 40)


class TestDrainMargin:
    def test_explicit_value_wins(self):
        assert _tracker(10, 20, 30, 40, 50).drain_margin(99.0) == 99.0

    def test_adapts_to_p75_once_enough_samples(self):
        t = _tracker(10, 20, 30, 40, 50)
        assert t.drain_margin(None) == t.quantile(0.75)

    def test_withheld_below_five_samples(self):
        """Four points cannot describe a distribution; guessing would drain wrongly."""
        assert _tracker(10, 20, 30, 40).drain_margin(None) is None


class TestRecordFailure:
    def test_a_failure_that_ran_long_raises_the_margin(self):
        t = _tracker(10, 20, 30, 40, 50)
        t.record_failure(600)
        assert t.quantile(1.0) == 600
        assert t.drain_margin(None) > 40

    def test_an_instant_failure_cannot_drag_the_margin_down(self):
        t = _tracker(600, 600, 600, 600, 600)
        for _ in range(20):
            t.record_failure(0.2)
        assert t.drain_margin(None) == 600

    def test_failures_before_any_completion_are_ignored(self):
        t = DispatchLatencyTracker()
        t.record_failure(3600)
        assert t.quantile(0.5) is None


class TestSummary:
    def test_reports_task_hours_and_drained(self):
        t = _tracker(3600, 3600)
        t.record_drained()
        out = t.summary()
        assert "task-hours" in out
        assert "Drained" in out
        assert t.drained == 1

    def test_empty_is_stated_not_crashed(self):
        assert "No completed rollouts" in DispatchLatencyTracker().summary()

    def test_all_drained_reports_count_without_completions(self):
        t = DispatchLatencyTracker()
        t.record_drained()
        t.record_drained()

        out = t.summary()

        assert "No completed rollouts" in out
        assert "Drained (not dispatched, no time left in the budget): 2" in out


class TestObservedElapsed:
    def test_reads_top_level(self):
        assert observed_elapsed({NG_ELAPSED_KEY: 12.5}) == 12.5

    def test_reads_response_metadata(self):
        assert observed_elapsed({"response": {"metadata": {NG_ELAPSED_KEY: 7.0}}}) == 7.0

    def test_missing_is_none(self):
        assert observed_elapsed({}) is None

    def test_non_numeric_is_none(self):
        assert observed_elapsed({NG_ELAPSED_KEY: "soon"}) is None

    def test_non_positive_is_none(self):
        assert observed_elapsed({NG_ELAPSED_KEY: 0}) is None
        assert observed_elapsed({NG_ELAPSED_KEY: -3}) is None
