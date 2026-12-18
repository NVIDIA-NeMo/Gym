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
"""The `gym eval resubmit` command flow that the recovery decisions of tests/unit_tests/eval/recovery/test_resume_drift_reported.py feed."""

from pathlib import Path

from tests.unit_tests.eval.recovery.test_resume_drift_reported import drift_journal
from tests.unit_tests.orchestration.test_eval_resubmit import _local_index as _local_index
from tests.unit_tests.orchestration.test_eval_resubmit import slurm_bin as slurm_bin


def test_inspect_reports_the_drift_of_a_submitted_run(tmp_path: Path, slurm_bin) -> None:
    from nemo_gym.orchestration.submit import inspect_recovery
    from tests.unit_tests.orchestration.test_eval_resubmit import _handle
    from tests.unit_tests.orchestration.test_resubmit_walltime import _timed_run

    job_dir = _timed_run(tmp_path)
    drift_journal(job_dir, ["servers.policy_model.responses_api_models.vllm_model.request_timeout_s"])

    out = inspect_recovery(*_handle(job_dir))

    assert out.decision.reason.endswith(
        "resumed across operational drift: servers.policy_model.responses_api_models.vllm_model.request_timeout_s"
    )
