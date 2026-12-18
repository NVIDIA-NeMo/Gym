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

from resources_servers.bunsenbench_chemistry_mcq.create_examples import AGENT_REF, build_example_rows


class TestCreateExamples:
    def test_build_example_rows_shape(self) -> None:
        rows = build_example_rows()
        assert len(rows) == 5
        for row in rows:
            assert row["agent_ref"] == AGENT_REF
            assert row["responses_create_params"]["input"]
            assert row["options"]
            assert row["expected_answer"]
            assert row["uuid"].startswith("bunsen:example:")
            assert row["metadata"]["source"] == "example"
            assert "question" not in row
            assert "options_text" not in row
            assert "grading_mode" not in row
