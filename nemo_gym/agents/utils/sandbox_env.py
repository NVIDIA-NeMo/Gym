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
"""The check of ``SandboxAccess.env`` that an agent runs on a seed that lends it a sandbox."""

from collections.abc import Sequence

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.agents.utils.sandbox_session import _SHELL_NAME
from nemo_gym.sandbox.access import SandboxAccess


# Begins the names of the variables that Gym sets for the harness itself, such as the process supervisor's marker.
_GYM_PREFIX = "NEMO_GYM_"


def check_sandbox_access_env(
    access: SandboxAccess | None,
    *,
    harness: str,
    reserved_prefixes: Sequence[str] = (),
    reserved_names: Sequence[str] = (),
) -> None:
    """Refuse a seed whose ``SandboxAccess.env`` holds an entry that ``harness`` cannot take.

    An agent calls this on every seed whose entries it forwards, before it creates or connects to a sandbox provider:
    in ``_seed_agent_session_state()``, and in ``_rebind_restored_agent_session_state()`` where it overrides that
    hook. The entries of an accepted seed are the agent's to forward to its harness in its own way. ``access`` is
    ``None`` for a seed that lends no sandbox, which has no entries to check.

    Three kinds of entries are refused:

    - A name of the harness's own settings: one that begins with one of ``reserved_prefixes``, or one of
      ``reserved_names``. A name that begins with ``NEMO_GYM_`` is refused for every harness.
    - A name that is not a shell variable name. A command that sets the entries, such as ``env(1)``, could take it
      for an option or for an assignment to another variable.
    - A value that holds a NUL character, which no environment variable can hold.

    One ``AgentSeedRejectedError`` reports all of them, so the seed fails once with HTTP 422 instead of being
    retried. It lists names only, because a value can be a credential.
    """
    env = access.env if access else {}
    prefixes = (*reserved_prefixes, _GYM_PREFIX)
    problems = {
        f"names with a reserved prefix ({', '.join(f'{prefix}*' for prefix in prefixes)})": [
            name for name in env if name.startswith(prefixes)
        ],
        f"reserved names ({', '.join(reserved_names)})": [name for name in env if name in reserved_names],
        "names that are not shell variable names": [name for name in env if not _SHELL_NAME.fullmatch(name)],
        "names whose value holds a NUL character": [name for name, value in env.items() if "\0" in value],
    }
    refused = [f"{problem}: {sorted(names)}" for problem, names in problems.items() if names]
    if refused:
        raise AgentSeedRejectedError(
            f"{harness} does not accept these SandboxAccess.env entries: " + "; ".join(refused)
        )
