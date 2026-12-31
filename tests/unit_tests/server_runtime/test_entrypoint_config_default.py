# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest

from nemo_gym import PARENT_DIR
from nemo_gym.server_runtime.entrypoint_flags import entrypoint_config_default


SERVER = """
class Base(BaseModel):
    limit: float = Field(default=600, gt=0)
    other: float = 5

class AgentConfig(Base):
    timeout: float = Field(
        default=10800,
        gt=0,
    )
    rollout_timeout_s: float | None = Field(default=None, ge=0)
    required: float
    computed: float = Field(default_factory=lambda: 3)

class Unrelated(BaseModel):
    timeout: int = 5

class Agent(SimpleResponsesAPIAgent):
    config: AgentConfig

if __name__ == "__main__":
    Agent.run_webserver()
"""


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("timeout", (True, 10800)),  # the server's config class wins over another class's declaration
        ("rollout_timeout_s", (True, None)),
        ("limit", (True, 600)),  # inherited from a base in the module
        ("required", (False, None)),
        ("computed", (False, None)),
        ("missing", (False, None)),
    ],
)
def test_the_server_config_default_is_read_from_source(tmp_path: Path, field: str, expected: tuple) -> None:
    entrypoint = tmp_path / "app.py"
    entrypoint.write_text(SERVER)
    assert entrypoint_config_default(entrypoint, field) == expected


def test_an_unreadable_entrypoint_settles_nothing(tmp_path: Path) -> None:
    assert entrypoint_config_default(tmp_path / "missing.py", "timeout") == (False, None)


@pytest.mark.parametrize(
    ("harness", "field"),
    [
        ("simple_agent", "sandbox_runner_timeout_seconds"),
        ("browsecomp_agent", "sandbox_runner_timeout_seconds"),
        ("browsecomp_agent", "rollout_timeout_s"),
        ("react_toolbelt_agent", "wall_clock_timeout_sec"),
        ("terminus_2_agent", "timeout"),
    ],
)
def test_shipped_harness_ceilings_have_readable_defaults(harness: str, field: str) -> None:
    # Resume compares an omitted ceiling at this default (`rollout_recovery._ceiling_default`).
    known, default = entrypoint_config_default(PARENT_DIR / "responses_api_agents" / harness / "app.py", field)
    assert known and (default is None or default > 0)
