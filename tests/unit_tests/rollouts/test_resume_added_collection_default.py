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
"""A collection setting that left the digest must not change the resume fingerprint of a run saved before it did.

``dispatch_connect_grace_s`` and ``environment_protocol_violation_stop_after`` each came with a default, and a Gym
recorded each in its digest before the setting left it. A run saved before the setting existed (its digest has no such
key) and a run saved with it (its digest has the default) both resume on a Gym that leaves it out of the digest.
"""

import json
from pathlib import Path
from typing import NamedTuple

import pytest

import nemo_gym.rollouts.rollout_recovery as recovery
from nemo_gym.config.config_types import ConfigError
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig
from nemo_gym.rollouts.rollout_recovery import (
    RunManifest,
    _configuration_identity,
    _digest,
    _without_null_defaults,
    config_identity_path_for,
    resume_drift_path_for,
    validate_resume,
)


class Setting(NamedTuple):
    name: str
    default: int | float  # as a Gym that recorded it took it: 3 and 3.0 digest differently
    other: int | float


GLOBAL = {
    "policy_model": {"responses_api_models": {"vllm_model": {"model": "demo-model", "request_timeout_s": 600}}},
}


@pytest.fixture(
    params=[
        Setting("dispatch_connect_grace_s", 60.0, 5.0),
        Setting("environment_protocol_violation_stop_after", 3, 5),
    ],
    ids=lambda setting: setting.name,
)
def setting(request: pytest.FixtureRequest) -> Setting:
    return request.param


@pytest.fixture(autouse=True)
def _fresh_digest_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """The registries of recorded digests are per process; each test starts with none, as a resuming job does."""
    monkeypatch.setattr(recovery, "_LEGACY_CONFIG_DIGESTS", {})
    monkeypatch.setattr(recovery, "_CONFIG_IDENTITIES", {})


def collection(**overrides) -> dict:
    return RolloutCollectionConfig(
        input_jsonl_fpath="in.jsonl", output_jsonl_fpath="out.jsonl", **overrides
    ).model_dump()


def without(config: dict, setting: Setting) -> dict:
    return {key: value for key, value in config.items() if key != setting.name}


def digest_with(config: dict, global_config: dict = GLOBAL, **setting) -> str:
    """The digest a Gym that recorded the setting took: it is in the collection identity."""
    identity = _configuration_identity(config, global_config, [])
    identity["collection"] = {**identity["collection"], **setting}
    return _digest(_without_null_defaults(identity))


def saved_run(tmp_path: Path, config: dict, *, digest: str | None = None, identity: bool = False) -> tuple[Path, Path]:
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n")
    materialized = tmp_path / "materialized.jsonl"
    materialized.write_text("")
    path = tmp_path / "rollouts_manifest.json"
    manifest = RunManifest.create(source, [], config, GLOBAL)
    saved_identity = config_identity_path_for(path)
    manifest.write(path)
    if digest is not None:
        manifest = manifest.model_copy(update={"config_digest": digest})
        manifest.write(path)
    if not identity:
        saved_identity.unlink(missing_ok=True)  # a manifest that saved only its digest
    # The run is resumed by another process, which knows nothing of the digests this one recorded saving it.
    recovery._LEGACY_CONFIG_DIGESTS.clear()
    recovery._CONFIG_IDENTITIES.clear()
    return path, materialized


def current(tmp_path: Path, config: dict, global_config: dict = GLOBAL) -> RunManifest:
    return RunManifest.create(tmp_path / "input.jsonl", [], config, global_config)


def test_the_setting_has_a_default_and_is_not_in_the_digest(setting: Setting) -> None:
    config = collection()
    assert config[setting.name] == setting.default and type(config[setting.name]) is type(setting.default)
    assert current_digest_ignores(config, setting)


def current_digest_ignores(config: dict, setting: Setting) -> bool:
    return _digest(_without_null_defaults(_configuration_identity(config, GLOBAL, []))) == _digest(
        _without_null_defaults(_configuration_identity({**config, setting.name: setting.other}, GLOBAL, []))
    )


def test_a_digest_only_run_saved_before_the_setting_existed_resumes(tmp_path: Path, setting: Setting) -> None:
    # Saved by a Gym whose collection config had no such key: its digest is the identity without it.
    before = digest_with(without(collection(), setting))
    path, materialized = saved_run(tmp_path, without(collection(), setting), digest=before)
    assert not config_identity_path_for(path).exists()

    resumed = validate_resume(path, current(tmp_path, collection()), materialized)

    assert resumed is not None and not resumed.identity_overridden
    assert not resume_drift_path_for(path).exists()


def test_a_digest_only_run_saved_with_the_default_still_resumes(tmp_path: Path, setting: Setting) -> None:
    born_with_default = digest_with(collection(), **{setting.name: setting.default})
    path, materialized = saved_run(tmp_path, collection(), digest=born_with_default)

    assert validate_resume(path, current(tmp_path, collection()), materialized) is not None
    # The setting is operational: resuming it with another value is not refused either.
    other = collection(**{setting.name: setting.other})
    assert validate_resume(path, current(tmp_path, other), materialized) is not None


def test_a_digest_only_harbor_run_resumes_across_both_default_changes(tmp_path: Path, setting: Setting) -> None:
    # The saved digest includes a collection default and predates Harbor's optional agent time limit.
    config = collection()
    before = {**GLOBAL, "harbor": {"environment_servers": {"harbor": {}}}}
    digest = digest_with(config, before, **{setting.name: setting.default})
    path, materialized = saved_run(tmp_path, config, digest=digest)

    harbor: dict[str, int | None] = {"agent_timeout_sec_override": None}
    after = {**GLOBAL, "harbor": {"environment_servers": {"harbor": harbor}}}
    assert validate_resume(path, current(tmp_path, config, after), materialized) is not None
    harbor["agent_timeout_sec_override"] = 21600
    with pytest.raises(ConfigError, match="incompatible resolved configuration"):
        validate_resume(path, current(tmp_path, config, after), materialized)


def test_a_non_default_value_is_operational_and_never_refuses(tmp_path: Path, setting: Setting) -> None:
    # A saved identity names the difference as operational, so a run saved with a non-default value resumes with the
    # drift recorded (first, so no digest recorded in this process knows the value).
    (tmp_path / "id").mkdir()
    other = collection(**{setting.name: setting.other})
    born_with_other = digest_with(other, **{setting.name: setting.other})
    path, materialized = saved_run(tmp_path / "id", other, digest=born_with_other, identity=True)
    saved_identity = _configuration_identity(other, GLOBAL, [])
    saved_identity["collection"][setting.name] = setting.other
    config_identity_path_for(path).write_text(json.dumps(_without_null_defaults(saved_identity)))
    assert validate_resume(path, current(tmp_path / "id", collection()), materialized) is not None
    (entry,) = [json.loads(line) for line in resume_drift_path_for(path).read_text().splitlines()]
    assert entry["operational_keys"] == [f"collection.{setting.name}"]

    # A run saved before the setting existed resumes with another value, with nothing to record.
    before = digest_with(without(collection(), setting))
    path, materialized = saved_run(tmp_path, without(collection(), setting), digest=before)
    assert validate_resume(path, current(tmp_path, other), materialized) is not None
    assert not resume_drift_path_for(path).exists()


@pytest.mark.parametrize("digest_only", [True, False])
def test_a_semantic_change_still_refuses(tmp_path: Path, setting: Setting, digest_only: bool) -> None:
    before = digest_with(without(collection(), setting))
    path, materialized = saved_run(tmp_path, without(collection(), setting), digest=before, identity=not digest_only)
    changed = {
        "policy_model": {"responses_api_models": {"vllm_model": {"model": "other-model", "request_timeout_s": 600}}}
    }

    with pytest.raises(ConfigError, match="incompatible resolved configuration") as raised:
        validate_resume(path, current(tmp_path, collection(), changed), materialized)

    if digest_only:
        assert "saved only a digest" in str(raised.value)
