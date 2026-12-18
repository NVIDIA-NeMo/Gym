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
#
# Public scoring example: MIT, Copyright (c) 2025 Jonathan Roberts.
# Source: https://github.com/jonathan-roberts1/zerobench/blob/0debbe43deddfe54f9965a6fdfd4f70a20d8ab62/README.md#code
# Full license: resources_servers/opencode_multimodal_benchmarks/third-party-notices.md
"""Deterministic scoring from the public ZeroBench evaluation example."""

import re


ANSWER_INSTRUCTION = (
    "\n\n\nLet's think step by step and give the final answer in curly braces, like this: {final answer}"
)


def score(prediction: str, answer: str) -> tuple[str, bool]:
    """Match the public last-brace extraction and case-insensitive exact comparison."""
    matches = re.findall(r"\{(.*?)\}", prediction.strip().lower())
    extracted = matches[-1] if matches else ""
    correct = extracted[: len(answer)].lower() == answer.strip().lower() and len(extracted) == len(answer.strip())
    return extracted, correct
