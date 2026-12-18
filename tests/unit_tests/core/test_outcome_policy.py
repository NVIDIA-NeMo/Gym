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

import json
from typing import get_args

import pytest
from pydantic import ValidationError

from nemo_gym.core.failure_kinds import (
    CANCELLED,
    KILL_SHAPED,
    PROVIDER_CREDENTIALS_REJECTED,
    PROVIDER_IO_TIMEOUT,
    PROVIDER_OOM_KILLED,
    PROVIDER_REQUEST_REJECTED,
    SHUTDOWN,
    FailureClass,
    FailureClassificationConfig,
    FailureStage,
)
from nemo_gym.core.outcome_policy import (
    OutcomeAction,
    OutcomePolicyConfig,
    StageOutcomePolicyConfig,
    StagePolicyConfig,
    applied_outcome_fields,
    choose_stage_outcome,
    declare_action_kind,
    environment_fault_policy,
    require_retry_or_fail,
)
from nemo_gym.trajectory.trajectory_record import SandboxObservation


@pytest.mark.parametrize(
    "stage,action,attribution",
    [
        ("agent", OutcomeAction.COUNT_AS_ZERO, FailureClass.MODEL),
        ("seed", OutcomeAction.RETRY, FailureClass.EVALUATION),
        ("verification", OutcomeAction.RETRY, FailureClass.EVALUATION),
        ("admission", OutcomeAction.FAIL, FailureClass.UNKNOWN),
        ("cleanup", OutcomeAction.FAIL, FailureClass.UNKNOWN),
        (None, OutcomeAction.FAIL, FailureClass.UNKNOWN),
    ],
)
def test_shared_oom_defaults_depend_on_origin(stage, action, attribution):
    decision = choose_stage_outcome(
        failure_kind=PROVIDER_OOM_KILLED, http_status=None, stage=stage, config=StageOutcomePolicyConfig()
    )
    assert decision.action == action
    assert decision.attribution == attribution


def test_partial_overrides_retain_stage_and_kind_defaults():
    config = StageOutcomePolicyConfig.model_validate_json(
        json.dumps({"by_stage": {"agent": {"by_failure_kind": {PROVIDER_IO_TIMEOUT: "fail"}}}})
    )
    agent = choose_stage_outcome(failure_kind=PROVIDER_OOM_KILLED, http_status=None, stage="agent", config=config)
    verifier = choose_stage_outcome(
        failure_kind=PROVIDER_OOM_KILLED, http_status=None, stage="verification", config=config
    )
    assert agent.action == OutcomeAction.COUNT_AS_ZERO
    assert agent.attribution == FailureClass.MODEL
    assert verifier.action == OutcomeAction.RETRY
    assert verifier.attribution == FailureClass.EVALUATION


def test_status_action_override_preserves_explicit_attribution():
    config = StageOutcomePolicyConfig.model_validate_json(
        json.dumps({"by_stage": {"agent": {"by_status_code": {"410": "fail"}}}})
    )
    decision = choose_stage_outcome(failure_kind=PROVIDER_OOM_KILLED, http_status=410, stage="agent", config=config)
    assert decision.action == OutcomeAction.FAIL
    assert decision.attribution == FailureClass.MODEL


def test_action_does_not_establish_attribution():
    config = StageOutcomePolicyConfig(
        by_stage={"agent": StagePolicyConfig(by_failure_kind={PROVIDER_IO_TIMEOUT: OutcomeAction.COUNT_AS_ZERO})}
    )
    decision = choose_stage_outcome(failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, stage="agent", config=config)
    assert decision.action == OutcomeAction.COUNT_AS_ZERO
    assert decision.attribution == FailureClass.EVALUATION
    # A partial model-valued override also retains the independently configured OOM rule.
    assert config.classification.by_stage["agent"].by_failure_kind[PROVIDER_OOM_KILLED] == FailureClass.MODEL


def test_explicit_oom_override_can_change_action_and_attribution():
    config = StageOutcomePolicyConfig.model_validate(
        {
            "by_stage": {
                "agent": {
                    "by_failure_kind": {PROVIDER_OOM_KILLED: "fail"},
                }
            },
            "classification": {"by_stage": {"agent": {"by_failure_kind": {PROVIDER_OOM_KILLED: "evaluation"}}}},
        }
    )
    decision = choose_stage_outcome(failure_kind=PROVIDER_OOM_KILLED, http_status=None, stage="agent", config=config)
    assert decision.action == OutcomeAction.FAIL
    assert decision.attribution == FailureClass.EVALUATION
    assert StageOutcomePolicyConfig.model_validate_json(config.model_dump_json()) == config


@pytest.mark.parametrize(
    "rules",
    [
        {"agent_execution": {}},
        {"setup": {}},
        {"agent": {"by_failure_kind": {"provider_oom_typo": "fail"}}},
        {"agent": {"by_status_code": {"600": "fail"}}},
    ],
)
def test_invalid_policy_facts_are_rejected_at_config_load(rules):
    with pytest.raises(ValidationError):
        StageOutcomePolicyConfig.model_validate({"by_stage": rules})


def test_stage_defaults_are_not_shared_mutable_state():
    modified = StageOutcomePolicyConfig()
    modified.by_stage["agent"].by_failure_kind[PROVIDER_OOM_KILLED] = OutcomeAction.FAIL
    assert (
        StageOutcomePolicyConfig().by_stage["agent"].by_failure_kind[PROVIDER_OOM_KILLED]
        == OutcomeAction.COUNT_AS_ZERO
    )


@pytest.mark.parametrize("stage", get_args(FailureStage))
def test_observation_uses_the_same_stage_vocabulary(stage):
    observation = SandboxObservation(role="agent", stage=stage)
    assert SandboxObservation.model_validate_json(observation.model_dump_json()).stage == stage


def test_observation_rejects_a_parallel_phase_vocabulary():
    with pytest.raises(ValidationError):
        SandboxObservation(role="agent", stage="agent_execution")
    with pytest.raises(ValidationError):
        SandboxObservation(role="agent", phase="agent_execution")
    assert SandboxObservation(role="agent").stage is None


def test_inconclusive_verification_retains_bounded_retry_default():
    decision = choose_stage_outcome(
        failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, stage="verification", config=StageOutcomePolicyConfig()
    )
    assert decision.action == OutcomeAction.RETRY
    assert decision.attribution == FailureClass.EVALUATION


def test_seed_does_not_gain_unsafe_general_retries():
    decision = choose_stage_outcome(
        failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, stage="seed", config=StageOutcomePolicyConfig()
    )
    assert decision.action == OutcomeAction.FAIL
    assert decision.attribution == FailureClass.EVALUATION


@pytest.mark.parametrize("kind", [CANCELLED, SHUTDOWN, KILL_SHAPED, PROVIDER_CREDENTIALS_REJECTED])
def test_verification_does_not_retry_stop_or_credentials_failures(kind):
    config = StageOutcomePolicyConfig(by_stage={"verification": {"by_failure_kind": {PROVIDER_OOM_KILLED: "retry"}}})
    decision = choose_stage_outcome(failure_kind=kind, http_status=None, stage="verification", config=config)
    assert decision.action == OutcomeAction.FAIL
    assert decision.attribution == FailureClass.EVALUATION


@pytest.mark.parametrize("stage", get_args(FailureStage))
def test_a_refused_sandbox_request_fails_in_every_stage_and_is_never_a_model_zero(stage):
    decision = choose_stage_outcome(
        failure_kind=PROVIDER_REQUEST_REJECTED, http_status=None, stage=stage, config=StageOutcomePolicyConfig()
    )
    assert decision.action == OutcomeAction.FAIL
    assert decision.attribution != FailureClass.MODEL


def test_action_precedence_status_then_kind_then_class_then_default():
    from nemo_gym.core.outcome_policy import OutcomePolicyConfig, choose_action

    config = OutcomePolicyConfig(
        default_action="fail",
        by_failure_class={"evaluation": "retry"},
        by_failure_kind={PROVIDER_OOM_KILLED: "count_as_zero"},
        by_status_code={"503": "verify"},
    )
    assert (
        choose_action(
            failure_kind=PROVIDER_OOM_KILLED, http_status=503, failure_class=FailureClass.EVALUATION, config=config
        )
        == "verify"
    )
    assert (
        choose_action(
            failure_kind=PROVIDER_OOM_KILLED, http_status=None, failure_class=FailureClass.EVALUATION, config=config
        )
        == "count_as_zero"
    )
    assert (
        choose_action(
            failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, failure_class=FailureClass.EVALUATION, config=config
        )
        == "retry"
    )
    assert (
        choose_action(
            failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, failure_class=FailureClass.UNKNOWN, config=config
        )
        == "fail"
    )


def test_stage_class_override_changes_class_rule_but_not_more_specific_action():
    config = StageOutcomePolicyConfig(
        classification=FailureClassificationConfig(
            by_stage={"agent": {"by_failure_kind": {PROVIDER_IO_TIMEOUT: "model"}}}
        ),
        by_stage={"agent": {"by_failure_class": {"model": "count_as_zero"}}},
    )
    assert (
        choose_stage_outcome(failure_kind=PROVIDER_IO_TIMEOUT, stage="agent", http_status=None, config=config).action
        == "count_as_zero"
    )
    config.by_stage["agent"].by_failure_kind[PROVIDER_IO_TIMEOUT] = OutcomeAction.FAIL
    decision = choose_stage_outcome(failure_kind=PROVIDER_IO_TIMEOUT, stage="agent", http_status=None, config=config)
    assert decision.action == "fail" and decision.attribution == FailureClass.MODEL


def test_omitted_class_is_not_an_explicit_unknown_class():
    from nemo_gym.core.outcome_policy import OutcomePolicyConfig, choose_action

    config = OutcomePolicyConfig(default_action="retry", by_failure_class={"unknown": "fail"})
    assert choose_action(failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, config=config) == "retry"
    assert (
        choose_action(
            failure_kind=PROVIDER_IO_TIMEOUT, http_status=None, config=config, failure_class=FailureClass.UNKNOWN
        )
        == "fail"
    )


def test_event_adapter_uses_supplied_classification_without_mutating_event():
    from nemo_gym.core.outcome_policy import OutcomePolicyConfig, failure_outcome_policy
    from nemo_gym.core.typed_exceptions import NgFailureEvent

    failure = NgFailureEvent(
        boundary="model",
        failure_kind="model_policy_response_timeout",
        failure_reason="request timed out",
        stage="agent",
    )
    before = failure.to_record()
    policy = OutcomePolicyConfig(default_action="fail", by_failure_class={"evaluation": "retry"})
    classification = FailureClassificationConfig(by_failure_kind={"model_policy_response_timeout": "evaluation"})
    assert failure_outcome_policy(failure, config=policy) == "fail"
    assert failure_outcome_policy(failure, config=policy, classification=classification) == "retry"
    assert failure.to_record() == before


def test_a_boundary_overlay_keeps_its_default_classification_under_a_partial_override() -> None:
    defaults = StageOutcomePolicyConfig(
        classification={
            "by_stage": {"agent": {"by_failure_kind": {"demo:cut_off": "evaluation", "demo:other": "model"}}}
        },
        by_stage={"agent": {"by_failure_class": {"evaluation": "retry"}}},
    )
    override = {"classification": {"by_stage": {"agent": {"by_failure_kind": {"demo:cut_off": "model"}}}}}

    policy = StageOutcomePolicyConfig.model_validate(StageOutcomePolicyConfig.overlay(defaults, override))

    kinds = policy.classification.by_stage["agent"].by_failure_kind
    assert (kinds["demo:cut_off"], kinds["demo:other"]) == ("model", "model")
    assert kinds[PROVIDER_OOM_KILLED] == "model"  # the shared default stays
    assert policy.by_stage["agent"].by_failure_class == {"evaluation": "retry"}
    # With no classification override at all, the boundary's classification stands.
    untouched = StageOutcomePolicyConfig.model_validate(StageOutcomePolicyConfig.overlay(defaults, {}))
    assert untouched.classification.by_stage["agent"].by_failure_kind["demo:cut_off"] == "evaluation"
    # The boundary's own rules still select the action, and the attribution follows the classification.
    cut_off = choose_stage_outcome(failure_kind="demo:cut_off", http_status=None, stage="agent", config=untouched)
    assert (cut_off.action, cut_off.attribution) == ("retry", "evaluation")
    other = choose_stage_outcome(failure_kind="demo:other", http_status=None, stage="agent", config=untouched)
    assert (other.action, other.attribution) == ("fail", "model")


def test_an_environment_fault_policy_classifies_its_kinds_and_retries_them_by_default() -> None:
    policy = environment_fault_policy("agent", ("demo:cut_off",))

    assert require_retry_or_fail(policy, "agent", ("demo:cut_off",)) is policy
    assert applied_outcome_fields(failure_kind="demo:cut_off", stage="agent", config=policy) == {
        "failure_outcome_action": "retry",
        "failure_outcome_attribution": "evaluation",
        "_ng_failure_stage": "agent",
    }
    # Other stages and the shared defaults are untouched.
    assert choose_stage_outcome(
        failure_kind=PROVIDER_OOM_KILLED, http_status=None, stage="agent", config=policy
    ).action == ("count_as_zero")


@pytest.mark.parametrize(
    "rules",
    [
        {"default_action": "count_as_zero"},
        {"by_failure_class": {"evaluation": "count_as_zero"}},
    ],
    ids=["default-action", "class-rule"],
)
def test_a_boundary_that_cannot_count_a_zero_refuses_that_action_for_its_kinds(rules: dict) -> None:
    policy = StageOutcomePolicyConfig.model_validate(
        StageOutcomePolicyConfig.overlay(
            environment_fault_policy("agent", ("demo:cut_off",)), {"by_stage": {"agent": rules}}
        )
    )

    with pytest.raises(
        ValueError, match="demo:cut_off supports only retry or fail at the agent stage, not count_as_zero"
    ):
        require_retry_or_fail(policy, "agent", ("demo:cut_off",))


def test_a_boundary_refuses_retry_for_a_kind_classified_as_the_model() -> None:
    # Recovery does not rerun a row attributed to the model, so the pairing would save a retry that never happens.
    policy = StageOutcomePolicyConfig.model_validate(
        StageOutcomePolicyConfig.overlay(
            environment_fault_policy("agent", ("demo:cut_off",)),
            {"classification": {"by_stage": {"agent": {"by_failure_kind": {"demo:cut_off": "model"}}}}},
        )
    )

    with pytest.raises(
        ValueError, match="demo:cut_off cannot be retried at the agent stage while it is classified as"
    ):
        require_retry_or_fail(policy, "agent", ("demo:cut_off",))
    # Leaving the same kind ungraded is consistent with the model attribution.
    ungraded = StageOutcomePolicyConfig.model_validate(
        StageOutcomePolicyConfig.overlay(policy, {"by_stage": {"agent": {"default_action": "fail"}}})
    )
    assert require_retry_or_fail(ungraded, "agent", ("demo:cut_off",)) is ungraded


def test_an_action_rule_names_only_the_namespaced_kinds_a_boundary_declared() -> None:
    kind = declare_action_kind("demo:declared_cut_off")

    assert StagePolicyConfig(by_failure_kind={kind: "retry"}).by_failure_kind[kind] == "retry"
    assert OutcomePolicyConfig(default_action="fail", by_failure_kind={kind: "retry"}).by_failure_kind[kind] == "retry"
    # An undeclared name, a misspelled registered one and a name that is not namespaced stay rejected.
    for name in ("demo:undeclared", "provider_oom_kild"):
        with pytest.raises(ValidationError, match="Unregistered failure kinds"):
            StagePolicyConfig(by_failure_kind={name: "retry"})
    with pytest.raises(ValueError, match="not a namespaced"):
        declare_action_kind("provider_oom_killed")
