# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from omegaconf import OmegaConf

from nemo_gym.config.global_config import GlobalConfigDictParser


def test_inherited_list_interpolations_keep_the_global_root() -> None:
    config = OmegaConf.create(
        {
            "upstream": "upstream.invalid",
            "base": {"allowed_domains": ["${upstream}"]},
            "child": {"_inherit_from": "base"},
        }
    )
    GlobalConfigDictParser()._recursively_swap_keys(config)
    assert config.child.allowed_domains[0] == "upstream.invalid"
