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
"""Tests for dependency-neutral deliverable classification."""

from pathlib import Path

from nemo_gym.environment.deliverables import IGNORE_FILES, is_deliverable


def test_is_deliverable_distinguishes_output_from_run_state(tmp_path: Path) -> None:
    output = tmp_path / "answer.txt"
    output.write_text("answer")
    run_state = tmp_path / "finish_params.json"
    run_state.write_text("{}")
    reference_files = tmp_path / "reference_files"
    reference_files.mkdir()

    assert is_deliverable(output)
    assert not is_deliverable(run_state)
    assert not is_deliverable(reference_files)
    assert {run_state.name, reference_files.name} <= IGNORE_FILES
