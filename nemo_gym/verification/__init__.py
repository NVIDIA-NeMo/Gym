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
"""Helpers that resources servers share for verifying submissions.

judge calls an LLM judge and routes a failed judge call to the failures sidecar (``call_judge``,
``judge_failsafe``); verifier_fixture runs in-process contract tests of a server's verifier; and
sandbox_verification grades a submission in a fresh, single-use sandbox or in one the caller holds.
sandbox_verification uses only the provider-neutral API; core sandbox APIs and providers live in
:mod:`nemo_gym.sandbox`.
"""

# Public API
from typing import TYPE_CHECKING

from nemo_gym._public_api import lazy_exports


if TYPE_CHECKING:
    from nemo_gym.verification.behavior_judgments import combine_behavior_flags, parse_behavior_judgments
    from nemo_gym.verification.judge import (
        JUDGE_FAILURES,
        JudgeError,
        JudgeGrading,
        call_judge,
        is_judge_failure,
        judge_failsafe,
        judge_provider_stopped,
        normalize_math_judge_verdict,
        record_parsed_judge_verdict,
        record_rejected_judge_reply,
        reraise_judge_errors,
    )
    from nemo_gym.verification.python_verifier import PythonVerifier, PythonVerifierError, VerifierSetupError
    from nemo_gym.verification.sandbox_verification import (
        RUNNER_FILE,
        SandboxVerificationConfig,
        SandboxVerificationError,
        run_verification_in_sandbox,
        run_verification_sandbox,
    )
    from nemo_gym.verification.test_script_network import unreachable_host_before_tests
    from nemo_gym.verification.verifier_fixture import (
        VerifierFixture,
        exercise_verifier_fixture,
        load_verifier_fixture,
    )
    from nemo_gym.verification.verifier_sandbox_pool import VerifierSandboxPool


# What code outside the library, such as servers, imports from this package. Each name's submodule loads
# on first use. Code inside nemo_gym imports the submodules directly.
_PUBLIC_API = {
    "JUDGE_FAILURES": "judge",
    "JudgeError": "judge",
    "JudgeGrading": "judge",
    "PythonVerifier": "python_verifier",
    "PythonVerifierError": "python_verifier",
    "RUNNER_FILE": "sandbox_verification",
    "SandboxVerificationConfig": "sandbox_verification",
    "SandboxVerificationError": "sandbox_verification",
    "VerifierFixture": "verifier_fixture",
    "VerifierSandboxPool": "verifier_sandbox_pool",
    "VerifierSetupError": "python_verifier",
    "call_judge": "judge",
    "combine_behavior_flags": "behavior_judgments",
    "parse_behavior_judgments": "behavior_judgments",
    "exercise_verifier_fixture": "verifier_fixture",
    "is_judge_failure": "judge",
    "judge_failsafe": "judge",
    "judge_provider_stopped": "judge",
    "load_verifier_fixture": "verifier_fixture",
    "normalize_math_judge_verdict": "judge",
    "record_parsed_judge_verdict": "judge",
    "record_rejected_judge_reply": "judge",
    "reraise_judge_errors": "judge",
    "run_verification_in_sandbox": "sandbox_verification",
    "run_verification_sandbox": "sandbox_verification",
    "unreachable_host_before_tests": "test_script_network",
}
__getattr__, __dir__ = lazy_exports(__name__, _PUBLIC_API)
__all__ = sorted(_PUBLIC_API)
