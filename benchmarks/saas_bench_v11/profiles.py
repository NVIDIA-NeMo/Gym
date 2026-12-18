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
"""Token and history contracts for the OpenCode + browser-use MCP agent.

These are agent settings, not OpenCode's own compaction settings. Browser-Use
owns the policy conversation; OpenCode delegates one pre-bound episode.
"""

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass(frozen=True)
class ActorProfile:
    """The Browser-Use policy's budgets and permitted history transformations."""

    profile: Literal["teammate", "legacy", "experimental"]
    purpose: Literal["evaluation", "grpo"]
    context_tokens: int
    output_tokens: int
    reasoning: bool
    compaction: bool
    pruning: bool | None
    trigger_chars: int | None
    trigger_tokens: int | None
    summary_output_tokens: int | None
    summary_max_chars: int | None
    summary_max_tokens: int | None
    compact_every_n_steps: int
    keep_last_items: int
    prompt_image_template_reserve_tokens: int
    actor_sdk_retries: bool | None

    def as_dict(self) -> dict:
        """Return the serialized contract for deployment and admission checks."""
        return asdict(self)


def actor_profile(*, profile: str, purpose: str) -> ActorProfile:
    """Resolve a named profile; GRPO never rewrites or prunes history.

    Summary output includes reasoning tokens. Evaluation's actor separates a
    complete leading reasoning block before enforcing the visible-summary cap.
    Rejected summaries must leave the previous history and memory untouched.
    """
    if profile not in {"teammate", "legacy", "experimental"}:
        raise ValueError(f"Unknown actor profile: {profile!r}")
    if purpose not in {"evaluation", "grpo"}:
        raise ValueError(f"Unknown purpose: {purpose!r}")
    experimental = profile == "experimental"
    evaluation = purpose == "evaluation"
    return ActorProfile(
        profile=profile,
        purpose="evaluation" if evaluation else "grpo",
        context_tokens=131072 if experimental else 65536,
        output_tokens=32768 if experimental else 4096 if profile == "teammate" else 16384,
        reasoning=True,
        compaction=evaluation,
        pruning=None if evaluation else False,
        trigger_chars=40000 if evaluation and not experimental else None,
        trigger_tokens=65536 if evaluation and experimental else None,
        summary_output_tokens=(4096 if profile == "teammate" else 16384) if evaluation else None,
        summary_max_chars=6000 if evaluation and not experimental else None,
        summary_max_tokens=16384 if evaluation and experimental else None,
        compact_every_n_steps=25,
        keep_last_items=6,
        prompt_image_template_reserve_tokens=8192,
        actor_sdk_retries=None if evaluation else False,
    )


LAUNCHER_SETTINGS = {
    "context_tokens": 65536,
    "output_tokens": 16384,
    "reasoning": False,
    "compaction": False,
    "pruning": False,
}
