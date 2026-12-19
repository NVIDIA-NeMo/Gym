# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Without ``reward_scorer``, every sample's reward is the task's first scorer's, never another scorer's."""

from pathlib import Path

from environment_servers.inspect.tests.conftest import live_server, prepare, requires_worker, toy_ref


@requires_worker
def test_a_sample_the_first_scorer_gave_no_score_does_not_take_its_reward_from_the_next_scorer(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_first_scorer_skips"), task_args={"count": 2})["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        skipped_status, skipped = live.run(rows[0], "r0")
        scored_status, scored = live.run(rows[1], "r1")

    # q0 has a score of the second scorer only (0.25). It is not a reward: the run's rewards come from one scorer.
    assert skipped_status == 200
    assert skipped.get("result") is None
    assert "skips_the_first_sample" in skipped["failure"]["failure_reason"]
    assert "gave the sample no score" in skipped["failure"]["failure_reason"]
    assert scored_status == 200
    assert scored["result"]["reward"] == 1.0
    assert scored["result"]["inspect_scores"] == {"skips_the_first_sample": 1.0, "always_a_quarter": 0.25}
