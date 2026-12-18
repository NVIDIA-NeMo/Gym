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
import hashlib
import json

import pytest

from nemo_gym.config.config_types import ConfigError
from nemo_gym.eval.rollout_reverification import validate_settle_source_snapshot
from nemo_gym.rollouts.rollout_recovery import run_lock


def test_queued_snapshot_rechecked_under_original_lock(tmp_path):
    names = [
        "rollouts.jsonl",
        "rollouts_failures.jsonl",
        "rollouts_manifest.json",
        "rollouts_materialized_inputs.jsonl",
        "rollouts_resolved_config.yaml",
        "rollouts_attempts.jsonl",
    ]
    expected = {}
    for name in names:
        (tmp_path / name).write_bytes(b"original")
        expected[name] = hashlib.sha256(b"original").hexdigest()
    source = tmp_path / "rollouts.jsonl"
    with run_lock(source):
        validate_settle_source_snapshot(source, json.dumps(expected))
    for name in names:
        (tmp_path / name).write_bytes(b"changed while queued")
        with run_lock(source), pytest.raises(ConfigError, match="changed while queued"):
            validate_settle_source_snapshot(source, json.dumps(expected))
        (tmp_path / name).write_bytes(b"original")
    for invalid in (
        {},
        {"../elsewhere": "a" * 64},
        expected | {"rollouts.jsonl": None},
        expected | {"rollouts.jsonl": "bad"},
    ):
        with run_lock(source), pytest.raises(ConfigError):
            validate_settle_source_snapshot(source, json.dumps(invalid))
    with run_lock(source), pytest.raises(ConfigError, match="Invalid rejudge source snapshot JSON"):
        validate_settle_source_snapshot(source, '{"rollouts.jsonl":')
    assert {name: (tmp_path / name).read_bytes() for name in names} == {name: b"original" for name in names}
