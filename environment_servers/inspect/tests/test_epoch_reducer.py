# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The task's epoch reducer gives the reward of a sample with one epoch too, as it does in Inspect's own run."""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from environment_servers.inspect.tests.conftest import (
    TOY_TASKS,
    live_server,
    prepare,
    requires_worker,
    toy_ref,
    worker_python,
)
from environment_servers.inspect.tests.stub_model_server import StubModelServer


TASK = "toy_single_epoch_reducer"
SCORER = "partial_credit"
COUNT = 6


def _inspect_alone(tmp_path: Path) -> dict[str, Any]:
    """The toy task run by Inspect alone against a stub endpoint that gives the same answers to the same prompts."""
    stub = StubModelServer().start()
    try:
        environment = {name: value for name, value in os.environ.items() if not name.lower().endswith("_proxy")} | {
            "NO_PROXY": "127.0.0.1"
        }
        done = subprocess.run(
            [
                str(worker_python()),
                str(TOY_TASKS.parent / "plain_inspect_eval.py"),
                str(TOY_TASKS),
                TASK,
                json.dumps({"count": COUNT}),
                stub.url,
                str(tmp_path / "inspect_logs"),
            ],
            capture_output=True,
            cwd=tmp_path,
            env=environment,
            timeout=600,
        )
    finally:
        stub.stop()
    assert done.returncode == 0, done.stderr.decode("utf-8", errors="replace")[-2000:]
    return json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])


@requires_worker
def test_a_reducer_that_changes_a_single_score_gives_the_reward_inspect_gives(tmp_path: Path):
    alone = _inspect_alone(tmp_path)
    scored = {sample: scores[SCORER] for sample, scores in alone["samples"].items()}
    reduced = alone["reduced"][SCORER]
    # The scorer gives 0.6 or 0.2 and the reducer turns them into 1 and 0, or the test compares nothing.
    assert set(scored.values()) == {0.6, 0.2}
    assert {reduced[sample] for sample, value in scored.items() if value == 0.6} == {1}
    assert {reduced[sample] for sample, value in scored.items() if value == 0.2} == {0}
    rows = prepare(tmp_path, toy_ref(TASK), task_args={"count": COUNT})["rows"]

    with live_server(tmp_path, max_workers=2) as live:
        replies = live.run_all(rows)

    assert [status for status, _ in replies] == [200] * COUNT
    results = [reply["result"] for _, reply in replies]
    assert {result["sample_id"]: result["reward"] for result in results} == reduced
    for result in results:
        assert result["mask_sample"] is False
        assert result["inspect_scores"] == {SCORER: result["reward"]}
        # The sample keeps the scorer's own value; only the reward is reduced.
        assert result["inspect_samples"][0]["scores"][SCORER]["value"] == scored[result["sample_id"]]
