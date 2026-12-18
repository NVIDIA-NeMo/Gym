# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from pydantic import BaseModel

from nemo_gym.core import NeMoGymResponse
from nemo_gym.trajectory import AgentEpisode, AgentObservationBundle
from responses_api_agents.nooa_agent.result import finalize_run_result
from responses_api_agents.nooa_agent.runner import NOOARunResult
from responses_api_agents.nooa_agent.termination import NOOATerminationReason
from responses_api_agents.nooa_agent.tests.test_gym_llm import model_response


@pytest.mark.parametrize(
    ("reason", "wire_reason", "expected_status"),
    [
        (None, None, "completed"),
        (NOOATerminationReason.POLICY_BUDGET_EXCEEDED, "policy_budget_exceeded", "incomplete"),
        (NOOATerminationReason.MAX_ITERATIONS_EXCEEDED, "max_iterations_exceeded", "incomplete"),
        (NOOATerminationReason.MAX_OUTPUT_TOKENS_EXCEEDED, "max_output_tokens_exceeded", "incomplete"),
        (NOOATerminationReason.LOOP_DETECTED, "loop_detected", "incomplete"),
        (NOOATerminationReason.INVALID_POLICY_OUTPUT, "invalid_policy_output", "incomplete"),
        (NOOATerminationReason.MODEL_REJECTED, "model_rejected", "failed"),
        (NOOATerminationReason.TIMEOUT_EXCEEDED, "timeout_exceeded", "incomplete"),
        (NOOATerminationReason.CANCELLED, "cancelled", "cancelled"),
        (NOOATerminationReason.INFRASTRUCTURE_ERROR, "infrastructure_error", "failed"),
    ],
)
def test_termination_projection_preserves_status_and_wire_values(
    reason: NOOATerminationReason | None, wire_reason: str | None, expected_status: str
) -> None:
    episode = AgentEpisode(
        response=NeMoGymResponse.model_validate(model_response()),
        observations=AgentObservationBundle(source="nooa", records=[], gaps=[]),
    )
    result = NOOARunResult(
        episode=episode,
        return_value=None,
        model_cookies={},
        resource_cookies={},
        termination_reason=reason,
    )

    response, observations = finalize_run_result(result)

    serialized_response = json.loads(response.model_dump_json())
    assert serialized_response["status"] == expected_status
    assert response.output == episode.response.output
    assert response.incomplete_details is None
    serialized_observations = json.loads(observations.model_dump_json())
    if wire_reason is None:
        assert serialized_response["error"] is None
        assert serialized_observations["gaps"] == []
    else:
        if wire_reason in {
            "policy_budget_exceeded",
            "invalid_policy_output",
            "max_iterations_exceeded",
            "max_output_tokens_exceeded",
            "loop_detected",
            "timeout_exceeded",
            "cancelled",
        }:
            assert serialized_response["error"] is None
        else:
            assert serialized_response["error"] == {
                "code": "server_error",
                "message": f"NOOA execution terminated with {wire_reason}.",
            }
        assert serialized_observations["gaps"] == [
            {"code": wire_reason, "invocation_id": None, "detail": f"NOOA execution terminated with {wire_reason}."}
        ]
        assert json.loads(json.dumps({"nooa_termination_reason": reason})) == {"nooa_termination_reason": wire_reason}


def test_cancellation_clears_response_error_and_preserves_partial_output_and_diagnostic() -> None:
    episode = AgentEpisode(
        response=NeMoGymResponse.model_validate(
            {**model_response(), "error": {"code": "server_error", "message": "stale model error"}}
        ),
        observations=AgentObservationBundle(source="nooa"),
    )
    diagnostic = "Caller cancelled after partial output."
    result = NOOARunResult(
        episode=episode,
        return_value=None,
        model_cookies={},
        resource_cookies={},
        termination_reason=NOOATerminationReason.CANCELLED,
        termination_error=diagnostic,
    )

    response, observations = finalize_run_result(result)

    assert response.status == "cancelled"
    assert response.error is None
    assert response.output == episode.response.output
    assert [gap.model_dump(mode="json") for gap in observations.gaps] == [
        {"code": "cancelled", "invocation_id": None, "agent_instance": None, "span_id": None, "detail": diagnostic}
    ]
    assert json.loads(observations.model_dump_json())["gaps"] == [
        {"code": "cancelled", "invocation_id": None, "detail": diagnostic}
    ]


def test_model_rejection_survives_worker_result_json_without_becoming_infrastructure_failure() -> None:
    from responses_api_agents.nooa_agent.sandbox_entrypoint import SandboxResult

    diagnostic = "400: Original provider error: unsupported request"
    result = NOOARunResult(
        episode=AgentEpisode(
            response=NeMoGymResponse.model_validate(model_response()),
            observations=AgentObservationBundle(source="nooa"),
        ),
        return_value=None,
        model_cookies={},
        resource_cookies={},
        termination_reason=NOOATerminationReason.MODEL_REJECTED,
        termination_error=diagnostic,
    )
    response, observations = finalize_run_result(result)
    artifact = SandboxResult(
        response=response,
        observations=observations,
        model_cookies={},
        resource_cookies={},
        termination_reason=result.termination_reason,
        termination_error=result.termination_error,
    )

    restored = SandboxResult.model_validate_json(artifact.model_dump_json())
    assert restored.error is None
    assert restored.termination_reason is NOOATerminationReason.MODEL_REJECTED
    restored_response, _ = finalize_run_result(restored.run_result())
    assert restored_response.status == "failed"
    assert restored_response.error.message == restored.termination_error == diagnostic


@pytest.mark.parametrize("reason", ["timeout", "agent_run_timeout", "transient", "legitimate", "unknown"])
def test_termination_reason_rejects_aliases_and_collector_routing_classes(reason: str) -> None:
    with pytest.raises(ValueError):
        NOOATerminationReason(reason)


@pytest.mark.parametrize("primary_transient", [False, True])
@pytest.mark.parametrize("cleanup_transient", [False, True])
def test_retry_classification_checks_primary_and_cleanup_with_cycles(
    primary_transient: bool, cleanup_transient: bool
) -> None:
    from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error

    primary = ConnectionError("primary transport") if primary_transient else ValueError("primary failure")
    cleanup = TimeoutError("cleanup timeout") if cleanup_transient else ValueError("cleanup failure")
    primary.nooa_cleanup_errors = (cleanup,)
    cleanup.__context__ = primary
    wrapper = RuntimeError("wrapper")
    wrapper.__cause__ = primary
    assert is_transient_infrastructure_error(wrapper) is (primary_transient or cleanup_transient)


def test_close_only_nontransient_cleanup_marker_does_not_loop() -> None:
    from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error

    error = ValueError("close-only failure")
    error.nooa_cleanup_errors = (error,)
    assert not is_transient_infrastructure_error(error)


@pytest.mark.parametrize("first_transient", [False, True])
@pytest.mark.parametrize("second_transient", [False, True])
def test_retry_classification_checks_all_cleanup_errors_with_cycles(
    first_transient: bool, second_transient: bool
) -> None:
    from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error

    primary = ValueError("task failure")
    first = ConnectionError("agent close") if first_transient else ValueError("agent close")
    second = TimeoutError("scope close") if second_transient else ValueError("scope close")
    primary.nooa_cleanup_errors = (first, second, first)
    first.__context__ = primary
    second.__cause__ = primary
    wrapper = RuntimeError("wrapper")
    wrapper.__cause__ = primary
    assert is_transient_infrastructure_error(wrapper) is (first_transient or second_transient)


@pytest.mark.parametrize(
    ("name", "module", "transient"),
    [
        ("Timeout", "litellm.exceptions", True),
        ("ServiceUnavailableError", "litellm.exceptions", True),
        ("AuthenticationError", "litellm.exceptions", False),
        ("Timeout", "other.lib", False),
    ],
)
def test_litellm_timeout_and_unavailable_are_transient(name: str, module: str, transient: bool) -> None:
    from responses_api_agents.nooa_agent.result import is_transient_infrastructure_error

    error = type(name, (Exception,), {"__module__": module})("model call failed")
    wrapper = RuntimeError("wrapper")
    wrapper.__cause__ = error
    assert is_transient_infrastructure_error(wrapper) is transient


class _StructuredResult(BaseModel):
    solution_description: str = "done"
    value: str = ""


def _completed(return_value: object, reason: NOOATerminationReason | None = None) -> NOOARunResult:
    return NOOARunResult(
        episode=AgentEpisode(
            response=NeMoGymResponse.model_validate(model_response()),
            observations=AgentObservationBundle(source="nooa", records=[], gaps=[]),
        ),
        return_value=return_value,
        model_cookies={},
        resource_cookies={},
        termination_reason=reason,
    )


@pytest.mark.parametrize(
    ("return_value", "expected"),
    [("\\boxed{4}", "\\boxed{4}"), (_StructuredResult(value=" North\n"), " North\n")],
)
def test_returned_answer_closes_a_completed_response(return_value: object, expected: str) -> None:
    result = _completed(return_value)
    before = list(result.episode.response.output)

    assert finalize_run_result(result)[0].output == before  # off unless the invocation asks for it
    response, _ = finalize_run_result(result, answer_message=True)

    assert response.output[:-1] == before
    final = response.output[-1]
    assert final.type == "message" and final.role == "assistant" and final.phase is None
    assert [block.text for block in final.content] == [expected]
    # Finalizing is repeated at session close; the stored episode must not accumulate answers.
    assert result.episode.response.output == before
    assert len(finalize_run_result(result, answer_message=True)[0].output) == len(before) + 1


@pytest.mark.parametrize(
    ("return_value", "reason"),
    [
        (None, None),
        ("", None),
        ("  \n", None),
        (_StructuredResult(), None),
        ({"value": "4"}, None),
        ("4", NOOATerminationReason.MAX_ITERATIONS_EXCEEDED),
        (_StructuredResult(value="4"), NOOATerminationReason.INFRASTRUCTURE_ERROR),
    ],
)
def test_no_answer_message_without_a_completed_returned_answer(
    return_value: object, reason: NOOATerminationReason | None
) -> None:
    result = _completed(return_value, reason)

    response, _ = finalize_run_result(result, answer_message=True)

    assert response.output == result.episode.response.output
