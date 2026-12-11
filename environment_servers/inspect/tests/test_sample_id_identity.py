# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample ids Gym keeps apart and a running Inspect eval call reads as one: the integer 1 and the string "1"."""

from pathlib import Path

import pytest

from environment_servers.inspect.tests.conftest import expected_reward, live_server, prepare, requires_worker, toy_ref


@requires_worker
@pytest.mark.parametrize("at_once", [True, False])
def test_in_batched_mode_ids_alike_as_text_each_get_their_own_result(tmp_path: Path, at_once: bool):
    rows = prepare(tmp_path, toy_ref("toy_ids_alike_as_text"))["rows"]
    assert [row["task_input"]["sample_id"] for row in rows] == [1, "1"]

    with live_server(tmp_path, samples_per_worker=2, max_workers=1) as live:
        replies = live.run_all(rows) if at_once else [live.run(row, f"r{index}") for index, row in enumerate(rows)]
        workers_started = live.server._pool._count

    assert [status for status, _ in replies] == [200, 200]
    for position, (_, reply) in enumerate(replies):
        result = reply["result"]
        assert result["mask_sample"] is False
        assert result["reward"] == expected_reward(f"Say the word output. ({position})")
        # Each result is its own sample's, with the id as the eval wrote it.
        assert result["sample_id"] == rows[position]["task_input"]["sample_id"]
        assert result["inspect_samples"][0]["id"] == rows[position]["task_input"]["sample_id"]
        assert result["inspect_samples"][0]["input"] == f"Say the word output. ({position})"
    # One eval call cannot take both ids, so the second sample ran in a worker of its own.
    assert workers_started == 2


@requires_worker
def test_the_task_metrics_count_both_samples_whose_ids_are_alike_as_text(tmp_path: Path):
    rows = prepare(tmp_path, toy_ref("toy_ids_alike_as_text"))["rows"]

    with live_server(tmp_path, max_workers=1) as live:
        results = [
            {**live.run(row, f"r{index}")[1]["result"], "_ng_task_index": index, "_ng_rollout_index": 0}
            for index, row in enumerate(rows)
        ]
        # The integer's sample gets a wrong answer here, so the two samples differ and one counted twice would show.
        results[0] = {**results[0], "reward": 0.0}
        results[0]["inspect_samples"][0]["scores"]["includes"]["value"] = "I"
        results[1]["inspect_samples"][0]["scores"]["includes"]["value"] = "C"
        in_order = live.post("/aggregate_metrics", {"verify_responses": results})[1]
        reversed_order = live.post("/aggregate_metrics", {"verify_responses": results[::-1]})[1]

    assert [row["sample_id"] for row in results] == [1, "1"]
    for metrics in (in_order, reversed_order):
        # Inspect computes over two samples, one right and one wrong, whichever order the rows came in.
        assert metrics["agent_metrics"]["inspect/toy_ids_alike_as_text/includes/accuracy"] == 0.5
        assert metrics["agent_metrics"]["inspect/toy_ids_alike_as_text/includes/unscored_samples"] == 0.0
        assert "inspect/metrics_error" not in metrics["agent_metrics"]
