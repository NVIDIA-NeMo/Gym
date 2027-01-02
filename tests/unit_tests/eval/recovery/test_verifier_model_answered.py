# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for _verifier_model_answered fallback and ID collision guards."""

from nemo_gym.eval.recovery.grading import _verifier_model_answered


def test_falls_back_to_ng_trial_observations_model_calls():
    verifiers = [{"model_calls": [{"response_id": "resp-judge-1"}]}]
    row = {
        "ng_trial_observations": {
            "model_calls": [
                {
                    "response_metadata": {
                        "response_id": "resp-judge-1",
                        "status_code": 200,
                        "response_status": "completed",
                        "finish_reason": "stop",
                    }
                }
            ]
        }
    }
    assert _verifier_model_answered(row, verifiers) is True


def test_fallback_returns_false_for_failed_or_cut_verifier_call():
    verifiers = [{"model_calls": [{"response_id": "resp-judge-cut"}]}]
    row = {
        "ng_trial_observations": {
            "model_calls": [
                {
                    "response_metadata": {
                        "response_id": "resp-judge-cut",
                        "status_code": 200,
                        "response_status": "completed",
                        "finish_reason": "length",
                    }
                }
            ]
        }
    }
    assert _verifier_model_answered(row, verifiers) is False


def test_ignores_none_and_empty_ids_to_prevent_cross_matching():
    verifiers = [{"model_calls": [{"model_call_id": None, "response_id": ""}]}]
    row = {
        "ng_trajectory": {
            "model_calls": [
                {
                    "model_call_id": None,
                    "response_metadata": {
                        "response_id": "",
                        "status_code": 200,
                        "response_status": "completed",
                        "finish_reason": "stop",
                    },
                }
            ]
        }
    }
    assert _verifier_model_answered(row, verifiers) is False
