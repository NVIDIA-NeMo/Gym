# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from responses_api_agents.opencode_agent.app import OpenCodeAgentConfig
from responses_api_agents.opencode_agent.tests.test_sandbox_extensions import episode, launch_config
from responses_api_agents.opencode_agent.tests.test_sandbox_sessions import setup  # noqa: F401


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is needed to exercise OpenCode plugin hooks")
def test_cached_date_plugin_hooks() -> None:
    subprocess.run(
        [shutil.which("node"), "--test", str(Path(__file__).with_name("test_cached_date.mjs"))],
        check=True,
        timeout=30,
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("observability", [False, True])
async def test_cached_date_in_sandbox_without_token_capture(setup, enabled: bool, observability: bool) -> None:
    agent, sandbox = setup
    assert agent.config.cache_prompt_date is False
    agent.config.cache_prompt_date = enabled
    agent.config.token_id_capture = False
    agent.server_client.global_config_dict.observability_enabled = observability
    response, _ = await episode(agent, sandbox)
    assert response.status == "completed"
    params, config = launch_config(sandbox)
    path = f"{sandbox.directory}/cached-date.js"
    assert (path in sandbox.files) is enabled
    assert (f"file://{path}" in config["plugin"]) is enabled
    assert "training-token-capture" not in params["env"]["OPENCODE_CONFIG_CONTENT"]
    if enabled:
        assert sandbox.files[path] == Path(__file__).parents[1].joinpath("cached-date.js").read_text()
        assert config["plugin"].index(f"file://{path}") > config["plugin"].index(
            f"file://{sandbox.directory}/task_environment.mjs"
        )
    sandbox.disconnect.assert_awaited_once()


def test_cached_date_rejects_opencode2(setup) -> None:
    agent, _ = setup
    with pytest.raises(ValidationError, match="cache_prompt_date requires OpenCode 1"):
        OpenCodeAgentConfig.model_validate(
            agent.config.model_dump() | {"cache_prompt_date": True, "opencode_version": "2.3.2"}
        )
