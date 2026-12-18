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

"""Versioned, model-independent requests used by every harness preset."""

from dataclasses import asdict, dataclass, field

from nemo_gym.rollouts import Verdict
from nemo_gym.rollouts.harness_capabilities import PriorityTier


SUITE = "harness-probes/v2"
ALL_EVIDENCE = tuple(f"TE-{i}" for i in range(1, 10))


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    evidence: tuple[str, ...] = ALL_EVIDENCE
    tool_steps: int = 2
    tool_exit_code: int = 0
    usage: bool = True
    http_errors: tuple[int, ...] = ()
    terminal_error: bool = False
    expected_reward: float = 1.0
    steps: bool = True
    judge_verifier: bool = False
    health_expectations: dict[str, Verdict] = field(default_factory=dict)
    tier: PriorityTier = "P0"
    compaction: bool | None = None

    def default_responses(self, *, final_responses: int = 1) -> list[dict]:
        """Build ordinary replies before execution; compaction requires an explicit schedule."""
        if self.compaction:
            raise ValueError("compaction scenario requires an explicit reply schedule for this harness")
        kinds = ["tool"] * self.tool_steps + ["final"] * final_responses
        return [
            {"kind": kind, "input_tokens": 20 + len(self.http_errors) + index, "output_tokens": 8}
            for index, kind in enumerate(kinds)
        ]

    def task(self) -> dict:
        """Only the task reaches the harness; expectations stay in the runner."""
        return {
            "task_id": self.name,
            "responses_create_params": {
                "input": [
                    {"role": "user", "content": "Run the requested shell checks, then report CONFORMANCE_DONE."}
                ],
            },
        }


SCENARIOS = (
    Scenario("tool_success", "Two successful tool executions, changed history, reasoning and a final answer."),
    Scenario("tool_failure", "A shell command exits 7, followed by recovery and a final answer.", tool_exit_code=7),
    Scenario(
        "usage_omitted",
        "The provider omits usage; counts must remain unknown.",
        usage=False,
        health_expectations={
            "model_call_missing_token_counts": "unhealthy",
            # The fixture deliberately supplies no counts to reconcile.
            "rollout_token_count_mismatch": "unobserved",
        },
    ),
    Scenario(
        "retry_429",
        "Two identical requests receive 429 before recovery.",
        http_errors=(429, 429),
        # A failed attempt has no tokens to account for, and the retry recovers: healthy.
    ),
    Scenario(
        "retry_500",
        "A model HTTP 500 is followed by recovery.",
        http_errors=(500,),
        # A failed attempt has no tokens to account for, and the retry recovers: healthy.
    ),
    Scenario(
        "model_error",
        "A terminal model HTTP 400 is reported to the EnvironmentServer with its error and retained evidence.",
        evidence=("TE-1", "TE-2", "TE-4", "TE-7", "TE-8"),
        tool_steps=0,
        http_errors=(400,),
        terminal_error=True,
        expected_reward=0.0,
        steps=False,  # The first request fails permanently; no model decision is returned.
        health_expectations={
            "rollout_ended_on_failed_model_call": "unhealthy",
            # Aggregate usage counts finished responses: an initial rejection must
            # retain a known zero total, even though the failed attempt has no usage.
            "rollout_token_count_mismatch": "healthy",
        },
    ),
    Scenario(
        "judge_verifier",
        "A model-backed verifier grades the final answer; judge calls have verifier ownership, not policy steps.",
        tool_steps=0,
        judge_verifier=True,
    ),
    Scenario("verifier_failure", "A completed trajectory receives a known zero reward.", expected_reward=0.0),
    Scenario(
        "context_compaction",
        "Automatic compaction during shell actions; retain the helper without creating a policy turn.",
        # Hermes protects the first three and last twenty messages. Build enough
        # real tool history for its automatic summarizer to have an eligible span.
        tool_steps=14,
        tier="P1",
        compaction=True,
    ),
)


def suite_manifest(scenarios: tuple[Scenario, ...]) -> dict:
    return {"version": SUITE, "scenarios": [asdict(scenario) for scenario in scenarios]}
