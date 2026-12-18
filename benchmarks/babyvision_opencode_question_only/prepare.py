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
"""BabyVision (388 rows) with the bare question: the user message is the image, the question and
the boxed-answer suffix, without benchmarks/babyvision_opencode's visual-reasoning instruction.
For models trained on OpenCode's own system prompt. Same data as benchmarks/babyvision_opencode.
"""

from pathlib import Path

from benchmarks.babyvision_opencode.prepare import prepare as prepare_babyvision


OUTPUT_FPATH = Path(__file__).parent / "data" / "babyvision_opencode_question_only_benchmark.jsonl"


def prepare() -> Path:
    return prepare_babyvision(OUTPUT_FPATH, question_only=True)


if __name__ == "__main__":
    prepare()
