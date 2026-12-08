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
"""A trial whose rows only reference their model-call requests (``model_call_payloads: reference`` or ``none``)."""

import json
import subprocess
import sys

from nemo_gym.eval.recovery.evidence import COLLECT_SCRIPT, CollectedEvidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.planner import decide_from_collected
from tests.helpers.recovery_health import fixture
from tests.unit_tests.eval.recovery.test_eval_recovery_gate import ident, inventory


REF = {"capture_file": "0-0.capture.jsonl", "call_index": 0, "model_call_id": "c0"}


def test_the_collector_says_which_requests_stay_in_the_capture(tmp_path) -> None:
    """The run host keeps the capture; the collector only says that a request is there, and reads nothing from it."""
    calls = [
        {"model_call_id": "c0", "request": None, "payload_ref": REF},
        {"model_call_id": "c1", "request": {"input": [{"type": "message"}]}},
        {"model_call_id": "c2", "request": None},
    ]
    row = ident(0, reward=1.0, ng_trajectory={"task_id": "0", "rollout_id": "r", "model_calls": calls})
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inventory(1)))
    (artifacts / "rollouts.jsonl").write_text(json.dumps(row) + "\n")
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )

    observed = CollectedEvidence.model_validate_json(raw.stdout).results[0]["ng_trial_observations"]["model_calls"]

    assert [call["request_referenced"] for call in observed] == [True, False, False]
    assert [call["input_items"] for call in observed] == [None, [{"type": "message"}], None]
    assert all("payload_ref" not in call and "request" not in call for call in observed)


def test_a_trial_with_referenced_requests_reports_that_kind_not_a_join_gap() -> None:
    """Its tool results cannot be joined on the run host's evidence: reported as referenced requests, and the trial is
    still observed through its bound grading."""
    collected = fixture()
    for call in collected.results[0]["ng_trial_observations"]["model_calls"]:
        call["input_items"] = None
        call["request_referenced"] = True
    decision = decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)

    passed, reason, report = trial_verdict(decision, collected)

    assert passed is True and report["exact"] is True, reason
    assert report["trajectory_evidence"] == {
        "incomplete": 1,
        "trials": 1,
        "kinds": {"model_call_requests_referenced": 1},
    }
