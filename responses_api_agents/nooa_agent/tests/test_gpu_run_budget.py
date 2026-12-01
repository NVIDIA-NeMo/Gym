# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""self.gpu.run's run time counts from its start on the GPU, not from its submission."""

import importlib.util
import sys
from pathlib import Path

from responses_api_agents.nooa_agent.local_sandbox_runner import SANDBOX_DIR


def _queue_protocol():
    spec = importlib.util.spec_from_file_location("gym_sandbox_queue_protocol", SANDBOX_DIR / "queue_protocol.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pool_run_budget(request: dict, started_at: float) -> float:
    """The worker pool's budget for a claimed job (the GPU worker pool's rule)."""
    return min(request["timeout_secs"], max(0.0, request["deadline"] - started_at))


def test_a_job_that_waited_in_the_queue_still_gets_its_whole_run_time(tmp_path: Path) -> None:
    protocol = _queue_protocol()
    task = tmp_path / "runs" / "episodes" / "e1"
    task.mkdir(parents=True)

    def request(**queue: float) -> dict:
        return protocol.new_request(
            command="python3 train.py", stdin=None, cwd=task, task_root=task, environment={}, timeout=3600, **queue
        )

    capped = request(queue_wait=1800)
    created = capped["created_at"]
    assert capped["timeout_secs"] == 3600 and capped["deadline"] == created + 1800 + 3600
    for waited in (0, 600, 1800):  # started on the GPU after this long in the queue
        assert pool_run_budget(capped, created + waited) == 3600
    # Past the queue bound the job gets less, and nothing once the deadline passed.
    assert pool_run_budget(capped, created + 3000) == 2400
    assert pool_run_budget(capped, created + 5400) == 0
    # Without queue_wait (other users of the protocol): the old queue-plus-run deadline.
    old = request()
    assert old["deadline"] == old["created_at"] + 3600
    assert pool_run_budget(old, old["created_at"] + 600) == 3000
