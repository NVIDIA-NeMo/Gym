#!/bin/bash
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

# Use this file to install test dependencies and run the LLM judge evaluation.
# It will be copied to /tests/test.sh and run from the working directory.

# Copy agent output files to verifier directory for preservation and evaluation
cp /app/trace.md /logs/verifier/trace.md 2>/dev/null || echo "Warning: trace.md not found"
cp /app/answer.txt /logs/verifier/answer.txt 2>/dev/null || echo "Warning: answer.txt not found"

echo "DEBUG: Running llm_judge.py..."

# Run the LLM judge evaluation (reads from /logs/verifier/)
uv run /tests/llm_judge.py 2>&1 || echo "ERROR: uv run failed with exit code $?"

echo "DEBUG: Script completed"
