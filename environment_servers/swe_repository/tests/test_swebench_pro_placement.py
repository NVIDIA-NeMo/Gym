# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from environment_servers.swe_repository.swebench_pro import SWEBenchProEnvironmentConfig
from nemo_gym.config import GlobalConfigDictParser
from resources_servers.swebench_pro.app import SWEBenchProResourcesServerConfig


@pytest.mark.parametrize(
    "kind,entrypoint", [("swebench_pro", "swebench_pro.py"), ("swebench_pro_v2", "swebench_pro_v2.py")]
)
def test_published_recipe_moves_allocation_parameters_to_its_own_environment(kind, entrypoint):
    path = Path(__file__).parents[3] / "resources_servers" / kind / "configs" / f"{kind}.yaml"
    parser = GlobalConfigDictParser()
    _, parts = parser.load_extra_config_paths([str(path)])
    config = OmegaConf.merge(*parts)
    parser._recursively_swap_keys(config)
    name = f"{kind}_resources_server"
    original = config[name].resources_servers[kind]
    original.num_workers = 3
    expected = OmegaConf.to_container(original.sandbox_config, resolve=True)
    parser._place_swe_pro_workspaces(config)
    server = SWEBenchProResourcesServerConfig.model_validate(
        {"name": name, "host": "localhost", "port": 1234, **original}
    )
    owner = SWEBenchProEnvironmentConfig.model_validate(
        {
            "name": server.workspace_environment.name,
            "host": "localhost",
            "port": 1235,
            **config[server.workspace_environment.name].environment_servers.swe_repository,
        }
    )
    assert owner.resources_name == name and owner.entrypoint == entrypoint
    assert owner.num_workers == server.num_workers == 3
    assert owner.sandbox_provider == "sandbox" and owner.sandbox_config == expected
    assert "sandbox_provider" not in original and "sandbox_config" not in original
