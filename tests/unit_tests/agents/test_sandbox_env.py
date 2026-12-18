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
from collections.abc import Sequence

import pytest

from nemo_gym.agents.base_responses_api_agent import AgentSeedRejectedError
from nemo_gym.agents.utils.sandbox_env import check_sandbox_access_env
from nemo_gym.sandbox.access import SandboxAccess


def lent_sandbox(env: dict[str, str]) -> SandboxAccess:
    """Access to a lent sandbox whose owner states ``env`` for the harness."""
    connection = {"provider_config_ref": "sandbox", "descriptor": {"sandbox_id": "task"}}
    return SandboxAccess(connection=connection, workdir="/app", env=env)


def refusal(env: dict[str, str], **arguments: object) -> str:
    """The detail of the refusal of ``env``, checked to be a terminal HTTP 422 that holds no part of a value."""
    with pytest.raises(AgentSeedRejectedError) as refused:
        check_sandbox_access_env(lent_sandbox(env), harness="Codex", **arguments)
    # A seed that another attempt cannot fix: HTTP 422 fails the episode once instead of a retried 500.
    assert refused.value.status_code == 422
    detail = refused.value.detail
    assert detail.startswith("Codex does not accept these SandboxAccess.env entries: ")
    assert not any(part in detail for value in env.values() for part in value.split("\0") if part)
    return detail


@pytest.mark.parametrize(
    "access",
    [
        None,
        lent_sandbox({}),
        # Each of the last three names resembles a reserved name without beginning with a reserved prefix.
        lent_sandbox(
            {
                "TASK_API_TOKEN": "task value",
                "PATH": "/task-bin",
                "PWD": "/app",
                "_lower_case9": "",
                "TASK_OPENAI_BASE_URL": "http://task.example",
                "MY_NEMO_GYM_VALUE": "x",
                "codex_home": "/task-home",
            }
        ),
    ],
    ids=["no_lent_sandbox", "no_entries", "valid_entries"],
)
def test_a_seed_whose_entries_the_harness_can_take_is_accepted(access: SandboxAccess | None) -> None:
    check_sandbox_access_env(access, harness="Codex", reserved_prefixes=("CODEX_", "OPENAI_"))


@pytest.mark.parametrize(
    ("reserved_prefixes", "names"),
    [
        (("CODEX_", "OPENAI_"), ["CODEX_HOME", "NEMO_GYM_SUPERVISOR", "OPENAI_BASE_URL"]),
        (["ANTHROPIC_"], ["ANTHROPIC_BASE_URL", "NEMO_GYM_SUPERVISOR"]),
        # Gym's own prefix is reserved for every harness, also one that reserves no prefix.
        ((), ["NEMO_GYM_SUPERVISOR"]),
    ],
)
def test_a_name_with_a_reserved_prefix_is_refused(reserved_prefixes: Sequence[str], names: list[str]) -> None:
    env = {"HOME": "/task-home", **{name: f"{name.lower()}-value" for name in reversed(names)}}
    prefixes = ", ".join(f"{prefix}*" for prefix in (*reserved_prefixes, "NEMO_GYM_"))
    # The refusal names the reserved entries in sorted order, and not the entry that the harness can take.
    assert refusal(env, reserved_prefixes=reserved_prefixes).endswith(
        f": names with a reserved prefix ({prefixes}): {names}"
    )


def test_a_reserved_name_is_refused() -> None:
    env = {"HOME": "/task-home", "OPENAI_BASE_URL": "http://model.invalid", "OPENAI_BASE_URL_OF_THE_TASK": "task-url"}
    # Only the name itself is reserved, not a longer name that begins with it.
    assert refusal(env, reserved_names=("OPENAI_API_KEY", "OPENAI_BASE_URL")).endswith(
        ": reserved names (OPENAI_API_KEY, OPENAI_BASE_URL): ['OPENAI_BASE_URL']"
    )


@pytest.mark.parametrize("name", ["BAD-NAME", "-i", "A=B", "1ST", "TWO WORDS", "TASK_TOKEN\n", ""])
def test_a_name_that_is_not_a_shell_variable_name_is_refused(name: str) -> None:
    env = {"HOME": "/task-home", name: "task-value"}
    assert refusal(env).endswith(f": names that are not shell variable names: {[name]}")


def test_a_value_that_holds_a_nul_character_is_refused() -> None:
    env = {"HOME": "/task-home", "TASK_TOKEN": "secret\0token"}
    assert refusal(env).endswith(": names whose value holds a NUL character: ['TASK_TOKEN']")


def test_one_refusal_lists_every_rejected_name_under_each_of_its_problems() -> None:
    env = {
        "HOME": "/task-home",
        "TASK_TOKEN": "secret\0token",
        "OPENAI_BAD-NAME": "bad\0name-value",
        "CODEX_HOME": "codex-home-value",
        "-i": "option-value",
    }
    assert refusal(env, reserved_prefixes=("CODEX_", "OPENAI_")) == (
        "Codex does not accept these SandboxAccess.env entries: "
        "names with a reserved prefix (CODEX_*, OPENAI_*, NEMO_GYM_*): ['CODEX_HOME', 'OPENAI_BAD-NAME']; "
        "names that are not shell variable names: ['-i', 'OPENAI_BAD-NAME']; "
        "names whose value holds a NUL character: ['OPENAI_BAD-NAME', 'TASK_TOKEN']"
    )
