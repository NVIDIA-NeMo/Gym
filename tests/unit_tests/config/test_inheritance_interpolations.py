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
