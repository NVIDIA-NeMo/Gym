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
"""The `job.sh` of each shipped Slurm example, byte for byte.

A change to how the script is rendered shows here as a diff to review. Regenerate with
`GYM_UPDATE_GOLDEN=1 pytest tests/unit_tests/orchestration/test_job_script_golden.py`.
"""

import os
from pathlib import Path

import pytest
import yaml

from nemo_gym.orchestration.api import SubmitConfig
from nemo_gym.orchestration.executors.slurm.script import build_sbatch_script


ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).parent / "fixtures"
EXAMPLES = [
    "slurm_vllm_ray_multi_node",
    "slurm_vllm_ray_multi_instance_multi_node",
    "slurm_vllm_service_wiring",
]


@pytest.mark.parametrize("example", EXAMPLES)
def test_the_job_script_of_each_example_is_unchanged(example, tmp_path):
    raw = yaml.safe_load((ROOT / "examples" / f"{example}.yaml").read_text())
    raw["job"] = {**raw.get("job", {}), "output_path": "/jobs"}
    config = SubmitConfig.model_validate(raw)
    compute = next(iter(config.compute.values()))
    benchmark_name, benchmark = next(iter(config.driver.benchmarks.items()))
    script = build_sbatch_script(config, benchmark_name, benchmark, compute, Path("/jobs") / benchmark_name)

    golden = FIXTURES / f"job_{example}.sh"
    if os.environ.get("GYM_UPDATE_GOLDEN"):
        golden.write_text(script)
    assert script == golden.read_text()
