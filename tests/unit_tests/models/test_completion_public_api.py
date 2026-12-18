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
"""Capture consumers can describe Responses output without gateway converters."""

import subprocess
import sys


def test_public_completion_items_does_not_load_unused_gateway_converters():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['nemo_gym.models.anthropic_converter'] = None
sys.modules['nemo_gym.models.chat_completions_converter'] = None
from nemo_gym.models.token_capture import completion_items
item = {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]}
assert completion_items({'output': [item]}) == [item]
""",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
