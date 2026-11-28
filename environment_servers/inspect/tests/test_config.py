# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The server's settings are pinned: adding one is a deliberate change, and none of them may name an eval."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from environment_servers.inspect.app import (
    InspectEnvironmentServerConfig,
    InspectEpisodeRequest,
    InspectTaskInput,
)
from nemo_gym.server_runtime import BaseEnvironmentServerConfig


CONFIG = Path(__file__).parents[1] / "configs" / "inspect.yaml"

# Every setting the server adds to the shared environment server settings. A task is named by a row, never here.
OWN_FIELDS = {
    "model_server",
    "model_name",
    "model_api",
    "judge_model_server",
    "model_roles",
    "worker_location",
    "trust_unreviewed_packages",
    "worker_python",
    "worker_packages",
    "samples_per_worker",
    "max_workers",
    "load_seed",
    "worker_max_samples",
    "judge_override",
    "worker_start_timeout_seconds",
    "model_call_timeout_seconds",
    "reward_scorer",
    "reward_if_unscored",
    "strict_tools",
    "allow_missing_modules",
    "keep_inspect_log",
    "worker_self_test",
    "artifacts_dir",
    "source_file_path",
    "metrics_timeout_seconds",
}
BASE = {"host": "127.0.0.1", "port": 1, "entrypoint": "app.py", "name": "inspect"}
MODEL = {"model_server": {"type": "responses_api_models", "name": "policy_model"}}


def test_the_config_fields_are_pinned():
    shared = set(BaseEnvironmentServerConfig.model_fields)
    assert set(InspectEnvironmentServerConfig.model_fields) - shared == OWN_FIELDS


def test_an_unknown_setting_is_refused_so_no_per_eval_setting_can_slip_in():
    with pytest.raises(ValidationError, match="extra_forbidden|Extra inputs"):
        InspectEnvironmentServerConfig(**BASE, **MODEL, bbq_subsets="Age")


def test_the_shipped_config_sets_only_known_fields_and_keeps_the_safe_defaults():
    block = yaml.safe_load(CONFIG.read_text())["inspect_environment_server"]["environment_servers"]["inspect"]
    config = InspectEnvironmentServerConfig(**{**BASE, **block})
    # The eval's code never runs on the host unless the run asks for it, and never untrusted code.
    assert config.worker_location == "sandbox"
    assert config.trust_unreviewed_packages is False
    assert config.samples_per_worker == 1
    assert config.judge_model_server is None


def test_batched_mode_is_capped_at_64_samples_per_worker():
    assert InspectEnvironmentServerConfig(**BASE, **MODEL, samples_per_worker=64).samples_per_worker == 64
    with pytest.raises(ValidationError):
        InspectEnvironmentServerConfig(**BASE, **MODEL, samples_per_worker=65)


def test_a_row_holds_the_task_its_arguments_the_sample_id_its_hash_and_the_load_seed_and_nothing_else():
    assert set(InspectTaskInput.model_fields) == {"task", "task_args", "sample_id", "sample_hash", "load_seed"}
    request = InspectEpisodeRequest.model_validate(
        {
            "episode_id": {"rollout_id": "r0"},
            "task": {
                "task_id": {"taskset": "inspect:inspect_evals/bbq", "task_id": "Age_00000"},
                "task_input": {
                    "task": "inspect:inspect_evals/bbq",
                    "task_args": {"subsets": "Age"},
                    "sample_id": "Age_00000",
                    "sample_hash": "0" * 64,
                },
            },
        }
    )
    assert request.task.task_input.sample_id == "Age_00000"
    with pytest.raises(ValidationError):
        InspectTaskInput(task="inspect:inspect_evals/bbq", sample_id=1, sample_hash="0" * 64, sample={"input": "x"})
