# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project NOOA outcomes into the response and evidence returned to Gym."""

from uuid import uuid4

import aiohttp
from openai.types.responses.response_error import ResponseError
from pydantic import BaseModel

from nemo_gym.core import NeMoGymResponse, NeMoGymResponseOutputMessage, NeMoGymResponseOutputText
from nemo_gym.trajectory import AgentObservationBundle
from responses_api_agents.nooa_agent.observability import finalize_observation_gaps
from responses_api_agents.nooa_agent.runner import NOOARunResult
from responses_api_agents.nooa_agent.termination import NOOATerminationReason, cleanup_errors


def set_response_lifecycle(
    response: NeMoGymResponse, reason: NOOATerminationReason | None, error: str | None
) -> NeMoGymResponse:
    """Keep policy termination visible without assigning an episode reward."""
    if reason is None:
        return response.model_copy(update={"status": "completed", "error": None})
    if reason in {
        NOOATerminationReason.POLICY_BUDGET_EXCEEDED,
        NOOATerminationReason.INVALID_POLICY_OUTPUT,
        NOOATerminationReason.CODE_RETRIES_EXHAUSTED,
        NOOATerminationReason.RESULT_VALIDATION_EXHAUSTED,
        NOOATerminationReason.MAX_ITERATIONS_EXCEEDED,
        NOOATerminationReason.MAX_OUTPUT_TOKENS_EXCEEDED,
        NOOATerminationReason.LOOP_DETECTED,
        # The worker's execution budget ran out: the rollout ends where it stands and is graded as such,
        # like any other policy termination, so the benchmark scores the miss instead of retrying it.
        NOOATerminationReason.TIMEOUT_EXCEEDED,
    }:
        return response.model_copy(update={"status": "incomplete", "error": None})
    if reason is NOOATerminationReason.CANCELLED:
        return response.model_copy(update={"status": "cancelled", "error": None})
    return response.model_copy(
        update={
            "status": "failed",
            "error": ResponseError(
                # Responses error codes are a closed OpenAI enum. Keep the
                # NOOA-specific reason in the message and rollout metadata.
                code="server_error",
                message=error or f"NOOA execution terminated with {reason}.",
            ),
        }
    )


def _returned_answer(return_value: object) -> str:
    """The exact output the task asked for: a string return, or a structured result's ``value`` field."""
    if isinstance(return_value, str):
        return return_value
    if isinstance(return_value, BaseModel) and "value" in type(return_value).model_fields:
        value = return_value.__dict__.get("value")
        return value if isinstance(value, str) else ""
    return ""


def _with_returned_answer(run_result: NOOARunResult, *, answer_message: bool) -> NeMoGymResponse:
    """Close a completed response with the answer the agent returned (``nooa.answer_message``).

    A CodeAct run ends on the ``return_result`` call, so the answer lives in the Python return value and the
    response has no closing assistant message. Graders that read the final message would see no answer. The
    appended message is the agent's own returned text, verbatim; it is not a model call and the trajectory
    record is left as the model produced it. A run that did not complete, or returned nothing, is unchanged.
    The message has an id no model call recorded, so token capture does not attribute it to a call.
    """
    response = run_result.episode.response
    answer = _returned_answer(run_result.return_value)
    if not answer_message or run_result.termination_reason is not None or not answer.strip():
        return response
    # No `phase`: a replay of the output through a Chat Completions model server refuses a message phase.
    message = NeMoGymResponseOutputMessage(id=f"msg_{uuid4().hex}", content=[NeMoGymResponseOutputText(text=answer)])
    return response.model_copy(update={"output": [*response.output, message]})


def finalize_run_result(
    run_result: NOOARunResult, *, answer_message: bool = False
) -> tuple[NeMoGymResponse, AgentObservationBundle]:
    """Preserve the final answer and capture gaps for a completed or partial run."""
    observations = finalize_observation_gaps(
        run_result.episode.observations,
        termination_reason=run_result.termination_reason,
        termination_error=run_result.termination_error,
    )
    observations.gaps = list({gap.model_dump_json(): gap for gap in observations.gaps}.values())
    return set_response_lifecycle(
        _with_returned_answer(run_result, answer_message=answer_message),
        run_result.termination_reason,
        run_result.termination_error,
    ), observations


# litellm is not a Gym dependency, so recognize its transient model errors by class, not by import.
_LITELLM_TRANSIENT = {"Timeout", "ServiceUnavailableError"}


def _is_litellm_transient(error: BaseException) -> bool:
    return any(
        cls.__module__.split(".")[0] == "litellm" and cls.__name__ in _LITELLM_TRANSIENT for cls in type(error).__mro__
    )


def is_transient_infrastructure_error(error: BaseException) -> bool:
    """Recognize retryable transport failures in task and retained cleanup errors."""
    seen: set[int] = set()
    pending = [error]
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        pending.extend(cleanup_errors(error))
        if isinstance(
            error, (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError, ConnectionError)
        ):
            return True
        if _is_litellm_transient(error):
            return True
        if isinstance(error, aiohttp.ClientResponseError):
            if error.status in {408, 425, 429} or error.status >= 500:
                return True
            continue
        cause = error.__cause__ or error.__context__
        if cause is not None:
            pending.append(cause)
    return False
