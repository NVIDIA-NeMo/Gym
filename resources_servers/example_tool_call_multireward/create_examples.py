# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json

from nemo_gym.openai_utils import (
    NeMoGymEasyInputMessage,
    NeMoGymResponseCreateParamsNonStreaming,
)


# (user query, expected city argument)
queries = [
    ("what's the weather in San Francisco?", "San Francisco"),
    ("how hot is it in New York today?", "New York"),
    ("tell me the forecast for Seattle", "Seattle"),
    ("is it raining in London right now?", "London"),
    ("weather in Tokyo please", "Tokyo"),
]

base_response_create_params = NeMoGymResponseCreateParamsNonStreaming(
    input=[
        {
            "role": "developer",
            "content": (
                "You are a helpful assistant. When the user asks about the weather, "
                "respond with exactly one get_weather tool call and no other text."
            ),
        },
    ],
    tools=[
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "The city to get the weather for.",
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ],
)

example_strs = []
for query, city in queries:
    example = base_response_create_params.model_copy(
        update={"input": base_response_create_params.input + [NeMoGymEasyInputMessage(role="user", content=query)]}
    )
    row = {
        "responses_create_params": example.model_dump(exclude_unset=True),
        "expected_call": {"name": "get_weather", "arguments": {"city": city}},
    }
    example_strs.append(json.dumps(row) + "\n")


with open("resources_servers/example_tool_call_multireward/data/example.jsonl", "w") as f:
    f.writelines(example_strs)
