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

"""NOOA termination reasons shared by runtime and response projection."""

import inspect
from enum import StrEnum
from types import FrameType

from aiohttp import ClientResponseError
from nooa.errors import GenerationError, IterationLimitExceeded, LoopDetectedError, RetryLimitExceeded
from nooa.strategies.codeact import CodeActSession, CodeActStrategy
from nooa.strategies.predict import PredictStrategy

from responses_api_agents.nooa_agent.gym_llm import (
    InvalidPolicyOutputError,
    OutputTokenLimitExceeded,
    PolicyCallBudgetExceeded,
)


class NOOATerminationReason(StrEnum):
    """Stable wire values describing why a NOOA rollout stopped."""

    POLICY_BUDGET_EXCEEDED = "policy_budget_exceeded"
    MAX_ITERATIONS_EXCEEDED = "max_iterations_exceeded"
    MAX_OUTPUT_TOKENS_EXCEEDED = "max_output_tokens_exceeded"
    LOOP_DETECTED = "loop_detected"
    INVALID_POLICY_OUTPUT = "invalid_policy_output"
    CODE_RETRIES_EXHAUSTED = "code_retries_exhausted"
    RESULT_VALIDATION_EXHAUSTED = "result_validation_exhausted"
    MODEL_REJECTED = "model_rejected"
    TIMEOUT_EXCEEDED = "timeout_exceeded"
    CANCELLED = "cancelled"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


def cleanup_errors(error: BaseException) -> tuple[BaseException, ...]:
    """Return cleanup failures retained on the primary exception, including itself."""
    return tuple(item for item in getattr(error, "nooa_cleanup_errors", ()) if isinstance(item, BaseException))


def _raising_frame(error: BaseException) -> FrameType | None:
    if error.__traceback__ is None:
        return None
    traceback = error.__traceback__
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    return traceback.tb_frame


def _generation_error_frame(error: BaseException) -> FrameType | None:
    # GenerationError is also available to arbitrary agent code. Recognize the
    # pinned strategies by the code that raised it, not its type or message alone.
    return _raising_frame(error) if type(error) is GenerationError else None


def _is_codeact_iteration_exhaustion(error: BaseException) -> bool:
    # Only the pinned CodeAct loop's own exhaustion stop is a gradable outcome.
    frame = _raising_frame(error) if type(error) is IterationLimitExceeded else None
    return frame is not None and frame.f_code is CodeActStrategy._run_generation.__code__


def _is_codeact_loop_stop(error: BaseException) -> bool:
    # Only the pinned loop guard's model-driven stop is a gradable outcome.
    frame = _raising_frame(error) if type(error) is LoopDetectedError else None
    return frame is not None and frame.f_code in (
        CodeActStrategy._loop_guard_before.__code__,
        CodeActStrategy._loop_guard_after.__code__,
    )


def _is_codeact_text_only_stop(error: BaseException) -> bool:
    # The pinned strategy raises GenerationError for this model-output guard too.
    # Require its raising frame and exhausted counter, not text copied by agent code.
    # The counter reaches the limit only right before that raise; other raises in the frame see it below.
    frame = _generation_error_frame(error)
    if frame is None or frame.f_code is not CodeActStrategy._run_generation.__code__:
        return False
    session = frame.f_locals.get("session")
    limit = frame.f_locals.get("max_text_only")
    return isinstance(session, CodeActSession) and type(limit) is int and 0 < limit <= session.consecutive_text_only


def _raised_in(error: BaseException, *functions: object) -> bool:
    frame = _raising_frame(error)
    return frame is not None and frame.f_code in {inspect.unwrap(function).__code__ for function in functions}


def _is_atom_missing_task_result(error: BaseException) -> bool:
    if type(error) is not RuntimeError or not str(error).startswith("Atom ended without a TaskResult"):
        return False
    # Imported here: the task runtime must not load nooa_atom's dependencies, and only Atom raises this message.
    from nooa_atom.gym import AtomHarness

    return _raised_in(error, AtomHarness.solve, AtomHarness._solve_plain)


def policy_termination(
    error: BaseException | None, *, model_error: BaseException | None = None
) -> tuple[NOOATerminationReason | None, str | None]:
    """Recognize NOOA strategy stops and model errors without hiding cleanup or outer failures."""
    seen: set[int] = set()
    while isinstance(error, Exception) and id(error) not in seen:
        seen.add(id(error))
        if cleanup_errors(error):
            break
        if error is model_error and isinstance(error, ClientResponseError) and 400 <= error.status <= 599:
            # Report this invocation's terminal model error for the environment's
            # outcome policy; unrelated HTTP and cleanup failures remain separate.
            return NOOATerminationReason.MODEL_REJECTED, str(error)
        if isinstance(error, OutputTokenLimitExceeded):
            return NOOATerminationReason.MAX_OUTPUT_TOKENS_EXCEEDED, str(error)
        if isinstance(error, PolicyCallBudgetExceeded):
            return NOOATerminationReason.POLICY_BUDGET_EXCEEDED, str(error)
        if isinstance(error, InvalidPolicyOutputError):
            return NOOATerminationReason.INVALID_POLICY_OUTPUT, str(error)
        if _is_codeact_text_only_stop(error):
            return NOOATerminationReason.INVALID_POLICY_OUTPUT, str(error)
        if _is_codeact_iteration_exhaustion(error):
            return NOOATerminationReason.MAX_ITERATIONS_EXCEEDED, str(error)
        if _is_codeact_loop_stop(error):
            return NOOATerminationReason.LOOP_DETECTED, str(error)
        # Model-caused stops, recognized by the pinned NOOA/Atom code that raised them (agent code can raise the same
        # types). Model API errors have their own budget and error, so they stay failures.
        if type(error) is RetryLimitExceeded and _raised_in(error, CodeActStrategy._run_generation):
            return NOOATerminationReason.CODE_RETRIES_EXHAUSTED, str(error)
        if (
            type(error) is GenerationError
            and error.__cause__ is not None
            and _raised_in(error, CodeActStrategy._handle_return_result)
        ):
            return NOOATerminationReason.RESULT_VALIDATION_EXHAUSTED, str(error)
        if _is_atom_missing_task_result(error):
            return NOOATerminationReason.INVALID_POLICY_OUTPUT, str(error)
        frame = _generation_error_frame(error)
        if frame is None or frame.f_code not in (
            CodeActStrategy._run_generation.__code__,
            PredictStrategy._execute_inner.__code__,
        ):
            break
        error = error.__cause__
    return None, None
