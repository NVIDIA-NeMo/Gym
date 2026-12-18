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
"""Shared sandbox failure-event construction from facts classified by each provider."""

from nemo_gym.core.failure_records import FailureBoundary, SandboxFailureDetails, SdkErrorDetails
from nemo_gym.core.typed_exceptions import NgFailureEvent, sdk_error_details
from nemo_gym.utils.exception_inspection import bounded_text


def sandbox_failure(
    *,
    operation: str,
    failure_kind: str,
    sandbox_id: str | None = None,
    cause: BaseException | None = None,
    reason: str | None = None,
    execution_id: str | None = None,
    provider: str | None = None,
    provider_status_reason: str | None = None,
    exit_code: int | None = None,
    http_status: int | None = None,
    foreign_error: SdkErrorDetails | None = None,
) -> NgFailureEvent:
    """Build a sandbox event from explicit facts; callers raise it ``from cause``.

    This shared factory does not classify SDK exceptions or choose policy actions.
    Each provider translates its SDK errors into a registered kind before calling
    it (for example, ``opensandbox_failure``). HTTP status must describe this
    operation, not a child failure; causes retain their own evidence.
    """
    # A caller-selected foreign_error replaces the default, which stores str(cause).
    if foreign_error is None and cause is not None and not isinstance(cause, NgFailureEvent):
        try:
            message = str(cause)
        except Exception:
            message = None  # A broken SDK formatter must not replace the observed failure.
        foreign_error = sdk_error_details(cause, message=message)
    failure = NgFailureEvent(
        boundary=FailureBoundary.SANDBOX,
        operation=operation,
        failure_kind=failure_kind,
        failure_reason=bounded_text(reason or f"Sandbox {operation} failed; remote outcome is unknown", 2000),
        # When wrapping an already typed failure, the child retains its HTTP facts.
        http_status=http_status,
        foreign_error=foreign_error,
        details=SandboxFailureDetails(
            sandbox_id=sandbox_id,
            execution_id=execution_id,
            provider=provider,
            provider_status_reason=bounded_text(provider_status_reason, 2000)
            if provider_status_reason is not None
            else None,
            exit_code=exit_code,
        )
        if any(value is not None for value in (sandbox_id, execution_id, provider, provider_status_reason, exit_code))
        else None,
    )
    failure.__cause__ = cause
    return failure
