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

from typing import Dict, List, Optional

from pydantic import ConfigDict, Field

from nemo_gym.server_runtime import BaseRunRequest, BaseVerifyRequest, BaseVerifyResponse


class ScicodeRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    problem_id: str
    sub_steps: List[dict]
    # {"<problem_id>.<step>": accumulated_code} produced by the agent.
    solutions: Optional[Dict[str, str]] = None


class ScicodeVerifyRequest(ScicodeRunRequest, BaseVerifyRequest):
    pass


class ScicodeVerifyResponse(BaseVerifyResponse):
    # Retain the agent's compact accounting records through verification. None
    # distinguishes historical final-step-only rollouts from whole-problem usage.
    token_usage_version: Optional[int] = None
    step_usage: Optional[List[dict]] = None
    # Declared so it survives into the rollout output (identifies the problem); the request's
    # sub_steps/solutions are intentionally not carried through to keep rollout rows small.
    problem_id: str = ""
    step_results: List[bool] = []
    num_steps_passed: int = 0
    num_steps_total: int = 0
    problem_accuracy: bool = False
    # Per-rollout sub-step pass fraction. As a numeric verify-response field it
    # gets the full generic statistics (mean/std/min/max/median) from the
    # RewardProfiler, which the aggregate-only pooled scalar cannot provide.
    subtask_accuracy: float = 0.0
    # Audit fields are aligned with step_results and contain only scored (non-prefilled) steps.
    scored_step_ids: List[str] = Field(default_factory=list)
    step_environment_results: List[Dict[str, bool]] = Field(default_factory=list)
    step_environment_errors: List[Dict[str, str]] = Field(default_factory=list)
    # Per scored sub-step, aligned with step_results, only when record_step_outputs is on (None otherwise):
    # {step_id, step_number, environment, status (executed | out_of_context | empty), passed, returncode,
    #  timed_out, duration_s, exception_class, stdout_tail, stderr_tail} plus `code` when record_step_code
    # is on too. The record describes the grading run that decided the step: the environment that passed
    # under the OR rule, else the last one tried; `environment` is None for a sentinel step that never ran.
    step_outputs: Optional[List[dict]] = None
    # Per scored sub-step, aligned with step_results, always recorded: how the grading run that decided the step
    # ended, {returncode, timed_out, exit}, `exit` typed by process_exit (`killed:<SIGNAL>` for a negative return
    # code; `not_run` for an out-of-context or empty step). Unlike step_outputs it carries no model output.
    step_exits: List[dict] = Field(default_factory=list)
