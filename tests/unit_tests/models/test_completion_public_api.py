# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
