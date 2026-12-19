# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gym eval run`` runs the ``rollout_collection_driver`` its config selects, written literally or interpolated."""

import signal
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import nemo_gym.artifacts.resolved_config as resolved_config
import nemo_gym.cli.eval as eval_cli
import nemo_gym.telemetry.setup as telemetry
from nemo_gym.rollouts.rollout_collection import RolloutCollectionConfig, RolloutCollectionHelper


DRIVER_MODULE = "selected_driver_for_test"


@pytest.mark.parametrize(
    "driver_config",
    [
        {"rollout_collection_driver": f"{DRIVER_MODULE}:run"},
        {"selected_driver": f"{DRIVER_MODULE}:run", "rollout_collection_driver": "${selected_driver}"},
    ],
    ids=["literal", "interpolated"],
)
def test_the_selected_driver_runs_in_place_of_built_in_collection_and_the_servers_shut_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver_config: dict[str, str]
) -> None:
    output = tmp_path / "output.jsonl"
    prepared = tmp_path / "output" / "preprocessed_datasets" / "train.jsonl"
    prepared.parent.mkdir(parents=True)
    prepared.write_text("{}\n")
    config = OmegaConf.create(
        {
            "output_jsonl_fpath": str(output),
            "split": "train",
            "reuse_existing_data_preparation": True,
            "require_complete": False,
            "disable_aggregation": True,
            **driver_config,
        }
    )

    driver_calls: list[tuple[RolloutCollectionConfig, dict]] = []

    async def run(rollout_collection_config: RolloutCollectionConfig, resolved: dict) -> None:
        driver_calls.append((rollout_collection_config, resolved))

    driver_module = types.ModuleType(DRIVER_MODULE)
    driver_module.run = run
    monkeypatch.setitem(sys.modules, DRIVER_MODULE, driver_module)

    built_in_calls: list[RolloutCollectionConfig] = []

    async def built_in(_self: RolloutCollectionHelper, collection_config: RolloutCollectionConfig) -> None:
        built_in_calls.append(collection_config)

    supervisor = MagicMock()
    monkeypatch.setattr(eval_cli, "get_global_config_dict", lambda: config)
    monkeypatch.setattr(eval_cli, "ServerSupervisor", MagicMock(return_value=supervisor))
    monkeypatch.setattr(
        eval_cli.GlobalConfigDictParser, "filter_for_server_instance_configs", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(eval_cli, "_validate_split_datasets_declared", lambda *args, **kwargs: None)
    monkeypatch.setattr(eval_cli, "_terminated", False)
    monkeypatch.setattr(eval_cli, "_finalize_live_exporters", lambda output_fpath: None)
    monkeypatch.setattr(RolloutCollectionHelper, "run_from_config", built_in)
    monkeypatch.setattr(resolved_config, "write_resolved_config", lambda *args, **kwargs: None)
    for name in ("configure_telemetry_env", "init_telemetry", "shutdown_telemetry"):
        monkeypatch.setattr(telemetry, name, lambda *args, **kwargs: None)

    previous_handler = signal.getsignal(signal.SIGTERM)
    try:
        eval_cli.e2e_rollout_collection()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    [(collection_config, resolved)] = driver_calls
    assert collection_config.rollout_collection_driver == f"{DRIVER_MODULE}:run"
    assert collection_config.input_jsonl_fpath == str(prepared)
    assert resolved["rollout_collection_driver"] == f"{DRIVER_MODULE}:run"
    assert built_in_calls == []
    supervisor.start.assert_called_once()
    supervisor.shutdown.assert_called_once()
    # The entry point leaves the global config, the source of the saved config, as written.
    assert OmegaConf.to_container(config)["rollout_collection_driver"] == driver_config["rollout_collection_driver"]
