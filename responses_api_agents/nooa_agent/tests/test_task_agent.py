# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The task text NOOA is given: what is taken from the request, and what is refused."""

import pytest

from nemo_gym.core import NeMoGymResponseCreateParamsNonStreaming
from responses_api_agents.nooa_agent.task_agent import _latest_user_text


def test_the_latest_user_message_is_the_task():
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {"role": "user", "content": "an earlier turn"},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Fix the test."},
                    {"type": "input_text", "text": "Then stop."},
                ],
            },
        ]
    )
    assert _latest_user_text(request) == "Fix the test.\nThen stop."
    assert _latest_user_text(NeMoGymResponseCreateParamsNonStreaming(input="plain")) == "plain"


def test_a_task_with_an_image_is_refused_not_run_without_it():
    # The entry point takes text. Before, the image was left out and the task ran as if it had none.
    request = NeMoGymResponseCreateParamsNonStreaming(
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Fix what the screenshot shows."},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "auto"},
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="'input_image' part; this agent takes text only"):
        _latest_user_text(request)
