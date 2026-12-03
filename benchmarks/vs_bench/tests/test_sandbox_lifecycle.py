# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in integration check against a Gym deployment using the Docker provider."""

import asyncio
import json
import os
from pathlib import Path
from subprocess import DEVNULL, PIPE, run
from uuid import uuid4

import pytest

from environment_servers.single_agent_turn_legacy.app import (
    SingleAgentTurnLegacyEnvironmentServer,
    SingleAgentTurnLegacyEnvironmentServerConfig,
)
from nemo_gym.client import ServerClient
from nemo_gym.config import BaseServerConfig, get_first_server_config_dict


HEAD_PORT = os.environ.get("VS_BENCH_TEST_HEAD_PORT")
INPUT = os.environ.get("VS_BENCH_TEST_REASONING_ROW")


@pytest.mark.skipif(
    not HEAD_PORT or not INPUT, reason="requires the running Docker VS-Bench reasoning config and a row"
)
async def test_cancel_active_author_worker_releases_sandbox_then_next_attempt_runs():
    client = ServerClient.load_from_global_config(
        BaseServerConfig(name="head_server", host="127.0.0.1", port=int(HEAD_PORT), entrypoint="")
    )
    name = "vs_bench_reasoning_environment_server"
    config = SingleAgentTurnLegacyEnvironmentServerConfig.model_validate(
        dict(get_first_server_config_dict(client.global_config_dict, name)) | {"name": name}
    )
    assert config.sandbox_config.network == "no_network"
    started: asyncio.Queue[str] = asyncio.Queue()

    class WatchingEnvironment(SingleAgentTurnLegacyEnvironmentServer):
        async def start_attempt_sandbox(self, *args, **kwargs):
            access = await super().start_attempt_sandbox(*args, **kwargs)
            started.put_nowait(access.connection.descriptor["sandbox_id"])
            return access

    owner = WatchingEnvironment(config=config, server_client=client)
    row = json.loads(Path(INPUT).read_text().splitlines()[0])
    row.update(
        _ng_task_index=int(uuid4().hex[:7], 16),
        _ng_rollout_index=0,
        task_source=config.agent_server.name,
    )
    pending = asyncio.create_task(owner.run_legacy(row))
    first = None
    try:
        first = await asyncio.wait_for(started.get(), 30)
        mode = run(
            ["docker", "inspect", "--format", "{{.HostConfig.NetworkMode}}", first],
            stdout=PIPE,
            stderr=PIPE,
            check=True,
        ).stdout.strip()
        assert mode == b"none"
        async with asyncio.timeout(30):
            while True:
                active = await asyncio.to_thread(
                    run,
                    [
                        "docker",
                        "exec",
                        first,
                        "sh",
                        "-c",
                        r"""for f in /proc/[0-9]*/cmdline; do
                            tr '\000' '\n' < "$f" 2>/dev/null |
                                grep -Eq '^/tmp/vsbench-[0-9a-f]+/sandbox_worker\.py$' && exit 0
                        done
                        exit 1""",
                    ],
                    stdout=DEVNULL,
                    stderr=DEVNULL,
                )
                if active.returncode == 0:
                    break
                if pending.done():
                    result = await pending
                    pytest.fail(
                        f"Attempt finished before cancellation: {result.get('_ng_failure_stage', 'completed')}"
                    )
                await asyncio.sleep(0.1)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, 40)
        assert run(["docker", "inspect", first], stdout=DEVNULL, stderr=DEVNULL).returncode != 0
        result = await asyncio.wait_for(owner.run_legacy(row | {"_ng_rollout_index": 1}), 90)
        second = started.get_nowait()
        assert second != first and result["author_worker_sandbox_id"] == second
        assert result["reward"] in (0.0, 1.0)
        assert run(["docker", "inspect", second], stdout=DEVNULL, stderr=DEVNULL).returncode != 0
        print(
            json.dumps(
                {"cancelled_sandbox_removed": first, "next_sandbox_removed": second, "next_reward": result["reward"]}
            )
        )
    finally:
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
