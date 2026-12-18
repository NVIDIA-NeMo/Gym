# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""OSWorld runner registry.

The Gym wrapper should preserve upstream OSWorld agent/runner contracts where
possible. This registry keeps those contracts explicit: each runner declares
which DesktopEnv class, action space, observation mode, and agent class it
expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Dict, Literal, Optional


RunnerKind = Literal[
    "gym_policy",
    "prompt_agent",
    "pointer_agent",
    "m3_agent",
    "nemotron_v3_nano_omni_agent",
    "model_protocol_agent",
    "qwen3_omni_agent",
]

MODEL_PROTOCOL_RUNNER_KINDS = frozenset({"nemotron_v3_nano_omni_agent", "model_protocol_agent"})


@dataclass(frozen=True)
class RunnerSpec:
    """Static wiring for one OSWorld-style runner."""

    name: str
    kind: RunnerKind
    env_class_path: str = "desktop_env.desktop_env.DesktopEnv"
    action_space: str = "pyautogui"
    observation_type: str = "screenshot"
    agent_class_path: Optional[str] = None
    agent_kwargs: Dict[str, Any] = field(default_factory=dict)
    model_protocol_id: Optional[str] = None


DEFAULT_RUNNER_NAME = "gym_pyautogui"


_PROMPT_AGENT = "mm_agents.agent.PromptAgent"
_POINTER_AGENT = "mm_agents.pointer.PointerAgent"
_M3_AGENT = "mm_agents.m3.M3Agent"
_NEMOTRON_V3_NANO_OMNI_AGENT = "responses_api_agents.osworld_agent.adapter_agents.NemotronV3NanoOmniAgent"
_QWEN3_OMNI_AGENT = "mm_agents.qwen3vl_agent.Qwen3VLAgent"


RUNNER_REGISTRY: Dict[str, RunnerSpec] = {
    # Backward-compatible path used by the current Gym integration. It keeps
    # Gym in charge of prompt construction and model calls.
    DEFAULT_RUNNER_NAME: RunnerSpec(
        name=DEFAULT_RUNNER_NAME,
        kind="gym_policy",
        action_space="pyautogui",
        observation_type="screenshot",
    ),
    # Native OSWorld PromptAgent path. We patch PromptAgent.call_llm to route
    # its already-constructed messages to the Gym policy model, but keep
    # PromptAgent's prompt/action parsing behavior. The unqualified
    # "prompt_agent" entry mirrors OSWorld's upstream PromptAgent defaults.
    "prompt_agent": RunnerSpec(
        name="prompt_agent",
        kind="prompt_agent",
        action_space="computer_13",
        observation_type="screenshot_a11y_tree",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_screenshot_pyautogui": RunnerSpec(
        name="prompt_agent_screenshot_pyautogui",
        kind="prompt_agent",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_computer_13": RunnerSpec(
        name="prompt_agent_computer_13",
        kind="prompt_agent",
        action_space="computer_13",
        observation_type="screenshot",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_a11y_tree_pyautogui": RunnerSpec(
        name="prompt_agent_a11y_tree_pyautogui",
        kind="prompt_agent",
        action_space="pyautogui",
        observation_type="a11y_tree",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_a11y_tree_computer_13": RunnerSpec(
        name="prompt_agent_a11y_tree_computer_13",
        kind="prompt_agent",
        action_space="computer_13",
        observation_type="a11y_tree",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_screenshot_a11y_tree_pyautogui": RunnerSpec(
        name="prompt_agent_screenshot_a11y_tree_pyautogui",
        kind="prompt_agent",
        action_space="pyautogui",
        observation_type="screenshot_a11y_tree",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_screenshot_a11y_tree_computer_13": RunnerSpec(
        name="prompt_agent_screenshot_a11y_tree_computer_13",
        kind="prompt_agent",
        action_space="computer_13",
        observation_type="screenshot_a11y_tree",
        agent_class_path=_PROMPT_AGENT,
    ),
    "prompt_agent_som_pyautogui": RunnerSpec(
        name="prompt_agent_som_pyautogui",
        kind="prompt_agent",
        action_space="pyautogui",
        observation_type="som",
        agent_class_path=_PROMPT_AGENT,
    ),
    # Official MiniMax M3 OSWorld scaffold. M3Agent owns its Anthropic
    # Messages transport, prompt, history, relative-coordinate parser, and
    # retry policy. Gym supplies the InferenceHub endpoint and wraps the
    # resulting actions in the normal rollout/evaluation envelope.
    "m3_agent": RunnerSpec(
        name="m3_agent",
        kind="m3_agent",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path=_M3_AGENT,
    ),
    # Nemotron's prompt, history, parser, and coordinate projection live in
    # the Gym adapter so the OSWorld dependency remains unmodified.
    "nemotron_v3_nano_omni_agent": RunnerSpec(
        name="nemotron_v3_nano_omni_agent",
        kind="nemotron_v3_nano_omni_agent",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path=_NEMOTRON_V3_NANO_OMNI_AGENT,
        agent_kwargs={
            "coordinate_type": "relative",
            "thinking": True,
        },
    ),
    "nemotron_super35_agent": RunnerSpec(
        name="nemotron_super35_agent",
        kind="model_protocol_agent",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path="responses_api_agents.osworld_agent.adapter_agents.OSWorldProtocolAgent",
        agent_kwargs={"coordinate_type": "relative", "thinking": True},
        model_protocol_id="nemotron-super35-tool-xml-v3",
    ),
    # Upstream OSWorld contains Qwen3VLAgent. Gym owns its transport/retry
    # compatibility for Qwen3-Omni instead of carrying direct model HTTP calls
    # in OSWorld. This runner is intentionally not used for Nemotron 3 Nano
    # Omni because the models have different prompts and output protocols.
    "qwen3_omni_agent": RunnerSpec(
        name="qwen3_omni_agent",
        kind="qwen3_omni_agent",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path=_QWEN3_OMNI_AGENT,
        agent_kwargs={
            "api_backend": "openai",
            "coordinate_type": "relative",
        },
    ),
    # OSWorld-Verified leaderboard's "Pointer Agent w/ Opus 4.7" path. This
    # keeps Pointer's own planner/executor/verifier loop intact and only wraps
    # it in Gym's rollout/evaluation envelope. Gym runtime glue maps policy
    # endpoint settings into PointerAgent and can disable optional Parallel-
    # backed web tools when no PARALLEL_API_KEY is available.
    "pointer_agent": RunnerSpec(
        name="pointer_agent",
        kind="pointer_agent",
        env_class_path="desktop_env.desktop_env_pointer.DesktopEnv",
        action_space="pyautogui",
        observation_type="screenshot",
        agent_class_path=_POINTER_AGENT,
        agent_kwargs={"provider_name": "anthropic"},
    ),
}


def load_attr(import_path: str) -> Any:
    """Load ``package.module.attr`` lazily."""

    module_name, attr_name = import_path.rsplit(".", 1)
    module = import_module(module_name)
    return getattr(module, attr_name)


def resolve_runner_spec(
    runner_name: str,
    *,
    action_space: Optional[str] = None,
    observation_type: Optional[str] = None,
    env_class_path: Optional[str] = None,
    agent_class_path: Optional[str] = None,
    agent_kwargs: Optional[Dict[str, Any]] = None,
) -> RunnerSpec:
    """Resolve configured runner values into an immutable spec."""

    if runner_name not in RUNNER_REGISTRY:
        allowed = ", ".join(sorted(RUNNER_REGISTRY))
        raise ValueError(f"Unknown OSWorld runner_name={runner_name!r}. Allowed: {allowed}")

    base = RUNNER_REGISTRY[runner_name]
    merged_agent_kwargs = dict(base.agent_kwargs)
    if agent_kwargs:
        merged_agent_kwargs.update(agent_kwargs)

    return RunnerSpec(
        name=base.name,
        kind=base.kind,
        env_class_path=env_class_path or base.env_class_path,
        action_space=action_space or base.action_space,
        observation_type=observation_type or base.observation_type,
        agent_class_path=agent_class_path or base.agent_class_path,
        agent_kwargs=merged_agent_kwargs,
        model_protocol_id=base.model_protocol_id,
    )
