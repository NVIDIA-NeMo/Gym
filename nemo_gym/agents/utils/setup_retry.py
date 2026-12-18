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
"""Retry a setup command that is safe to run twice when the sandbox provider fails to run it.

A sandbox that was just created or restored can refuse a connection for a few seconds even after it first answered,
so a seed's first commands can fail although the sandbox is fine. The provider does not retry a command itself: the
error can come after the command started, and running an arbitrary command twice is not safe. A caller whose command
is idempotent (a read, a ``mkdir -p``, an install that skips what is present) retries it here.
"""

import asyncio
import logging
from collections.abc import Callable
from time import monotonic

from nemo_gym.sandbox.api import AsyncSandbox
from nemo_gym.sandbox.providers.base import SandboxExecResult


LOG = logging.getLogger(__name__)


async def exec_idempotent(
    sandbox: AsyncSandbox,
    command: str,
    *,
    what: str,
    attempts: int = 3,
    delay_s: float = 2.0,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int | float | None = None,
    give_up: Callable[[Exception], bool] | None = None,
) -> SandboxExecResult:
    """Run ``command``, retrying when ``sandbox.exec`` raises; a returned result, any exit code, ends the retries.

    ``cwd`` and ``env`` are passed to ``sandbox.exec``. ``timeout_s`` is the budget of all attempts and the waits
    between them together, including the time a provider waits for capacity before it runs the command, which its
    own command timeout does not cover. Each attempt gets what is left of the budget. Once it is spent no attempt
    is started, and one that is running is cancelled: the last error is raised, or, when no attempt raised, the
    result a provider returns for a command that timed out (``error_type="timeout"``). The wait doubles after each
    failed attempt (2 s, then 4 s). The last error is also raised once ``attempts`` run out.

    ``give_up`` names the errors that no later attempt can change, such as a sandbox that its provider reports
    killed. Such an error is raised at once, without another attempt.

    Use only for commands that are safe to run twice, and at the same time: the error can arrive after the command
    started, so a retry may begin while the first attempt is still running in the sandbox.
    """
    deadline = None if timeout_s is None else monotonic() + timeout_s
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        remaining = None if deadline is None else deadline - monotonic()
        if remaining is not None and remaining <= 0:
            break
        try:
            async with asyncio.timeout(remaining) as budget:
                return await sandbox.exec(command, cwd=cwd, env=env, timeout_s=remaining)
        except Exception as error:
            if budget.expired():
                break
            last_error = error
            if give_up is not None and give_up(error):
                raise
            wait = delay_s * 2 ** (attempt - 1)
            if attempt == attempts or (deadline is not None and monotonic() + wait >= deadline):
                raise
            LOG.warning("%s failed (attempt %d/%d): %r; retrying", what, attempt, attempts, error)
            await asyncio.sleep(wait)
    if last_error is not None:
        raise last_error
    LOG.warning("%s did not finish within its budget of %gs", what, timeout_s)
    return SandboxExecResult(stdout=None, stderr=None, return_code=-1, error_type="timeout")
