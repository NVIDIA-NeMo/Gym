# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The recipe of the docs page, run through the real ``gym`` command against the stub model endpoint.

The command is read from the page, so a flag the page shows and the CLI does not take fails here. Only what needs a
network or a real model is replaced: the eval (a toy task file) and the endpoint (the stub).
"""

import json
import os
import re
import shlex
import socket
import subprocess
import sys
from pathlib import Path

from environment_servers.inspect.tests.conftest import expected_reward, requires_worker, toy_ref, worker_python
from environment_servers.inspect.tests.stub_model_server import StubModelServer


REPO_ROOT = Path(__file__).resolve().parents[3]
PAGE = REPO_ROOT / "fern/versions/latest/pages/agent-interactions/inspect.mdx"
SAMPLES = 3
# The toy task's prompt for each sample id.
PROMPTS = {f"q{index}": f"Say the word output. ({index})" for index in range(SAMPLES)}
# With this salt the stub answers one of these prompts incorrectly, so a reward given to another sample shows.
SALT = "mixed"


def documented_command() -> list[str]:
    """The tokens of the page's one ``gym eval run inspect:`` command."""
    blocks = re.findall(r"```bash\n(.*?)```", PAGE.read_text(encoding="utf-8"), flags=re.DOTALL)
    commands = [block for block in blocks if block.lstrip().startswith("gym eval run inspect:")]
    assert len(commands) == 1, "Expected one `gym eval run inspect:` recipe on the page"
    return shlex.split(commands[0].replace("\\\n", " "))


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def stub_recipe(tokens: list[str], stub_url: str, tmp_path: Path) -> list[str]:
    """The documented command with the eval and the endpoint replaced, and its output kept under ``tmp_path``."""
    replaced = {
        "inspect:inspect_evals/bbq": toy_ref("toy"),
        "+inspect.task_args.subsets": f"+inspect.task_args.count={SAMPLES}",
        "+inspect.limit": f"+inspect.limit={SAMPLES}",
        "+policy_base_url": f"+policy_base_url={stub_url}/v1",
        "+policy_api_key": "+policy_api_key=stub-key",
        "+policy_model_name": "+policy_model_name=stub-model",
    }
    recipe = []
    for token in tokens[1:]:
        key = token.partition("=")[0]
        assert key in replaced or token in ("eval", "run", "+inspect.worker_location=host"), (
            f"The page's recipe has a token this test does not know: {token}"
        )
        recipe.append(replaced.get(key, token))
    return [
        *recipe,
        # A task file is not a reviewed package, and the worker environment is the one the other tests use.
        "+inspect.trust_unreviewed_packages=true",
        f"+inspect.worker_python={worker_python()}",
        f"+inspect.output_root={tmp_path / 'results'}",
        f"+head_server.port={free_port()}",
    ]


@requires_worker
def test_the_documented_recipe_runs_end_to_end_against_a_stub_endpoint(tmp_path: Path) -> None:
    tokens = documented_command()
    assert tokens[:4] == ["gym", "eval", "run", "inspect:inspect_evals/bbq"]
    expected = {sample_id: expected_reward(prompt, SALT) for sample_id, prompt in PROMPTS.items()}
    assert set(expected.values()) == {0.0, 1.0}, "The selected samples need a correct and an incorrect answer"
    stub = StubModelServer().start()
    stub.salt = SALT
    try:
        done = subprocess.run(
            [str(Path(sys.executable).with_name("gym")), *stub_recipe(tokens, stub.url, tmp_path)],
            cwd=REPO_ROOT,
            env={**os.environ, "NEMO_GYM_INSPECT_WORKERS_DIR": str(tmp_path / "workers")},
            capture_output=True,
            text=True,
            errors="replace",
            timeout=900,
        )
    finally:
        stub.stop()
    assert done.returncode == 0, (done.stdout or "")[-3000:] + (done.stderr or "")[-3000:]
    (output_dir,) = (tmp_path / "results").iterdir()
    rollouts = [json.loads(line) for line in (output_dir / "rollouts.jsonl").read_text().splitlines()]
    rewards = {row["sample_id"]: row["reward"] for row in rollouts}
    rows = [json.loads(line) for line in (output_dir / "tasks.jsonl").read_text().splitlines()]
    assert sorted(row["task_input"]["sample_id"] for row in rows) == sorted(PROMPTS)
    # The model was asked each prepared sample's prompt, and each sample's reward is what the task's scorer gives
    # the stub's answer to that sample's own prompt.
    assert len(rollouts) == SAMPLES
    assert {request["text"] for request in stub.requests} == set(PROMPTS.values())
    assert rewards == expected
    ran = {row["sample_id"]: [sample["input"] for sample in row["inspect_samples"]] for row in rollouts}
    assert ran == {sample_id: [prompt] for sample_id, prompt in PROMPTS.items()}
    # Every model call went to the documented endpoint with the documented model name.
    assert {request["model"] for request in stub.requests} == {"stub-model"}
