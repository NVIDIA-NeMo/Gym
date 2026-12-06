# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Training-token capture through the thin agent, against a fake engine behind Gym's vLLM model server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="agent sessions run on Linux only")
_ROOT = Path(__file__).resolve().parents[3]


def _capture(tmp_path: Path, scenario: str, agent: str, **env: str) -> dict:
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "responses_api_agents.nooa_thin_agent.tests.capture_proof",
            scenario,
            str(tmp_path / "run"),
            agent,
        ],
        cwd=_ROOT,
        env={**{k: v for k, v in os.environ.items() if k != "OTLP_ENDPOINT"}, **env},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=300,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout[run.stdout.rindex("\n{\n") :])


@pytest.mark.parametrize(("agent", "mode"), [("shell", "embedded"), ("atom", "embedded"), ("atom", "sandboxed")])
def test_every_policy_call_is_captured_and_delivered_as_one_chain(tmp_path, agent, mode):
    row = _capture(tmp_path, "tool_success", agent, NOOA_THIN_CONFORMANCE_MODE=mode)
    capture = row["_ng_token_capture"]
    assert row["mask_sample"] is False and row["reward"] == 1.0
    # Two tool turns and the final answer: each request continued the call before it, token for token.
    assert (capture["n_calls"], capture["chains"], capture["roots"]) == (3, 1, 1)
    assert capture["terminal_attribution"]["chain"] == "delivered"
    assert capture["delivered_fraction"] == 1.0
    assert capture["unresolved_parent_calls"] == 0 and capture["parent_link_failures"] == {}
    assert row["output_items_with_generation_token_ids"] == 3


def test_a_rollout_that_compacts_its_history_is_masked(tmp_path):
    # Known limit of Gym's local rebuild, not of this agent: after a collapse the next request no longer
    # continues the call before it, so the chain is broken and the rollout is kept out of the loss.
    row = _capture(tmp_path, "context_compaction", "atom")
    capture = row["_ng_token_capture"]
    assert row["mask_sample"] is True
    assert capture["terminal_attribution"]["chain"] == "broken"
    assert capture["unresolved_parent_calls"] == 1
