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

"""The environment server accepts the identity the loader records (dataset digest and the per-row digest keys).

Lives with the server tests so the core unit run never imports the server package, whose coverage the server
suite measures.
"""

from environment_servers.harbor.app import HarborTasksetConfig
from environment_servers.harbor.task_data import TaskData
from nemo_gym.data.tasks.harbor import DATASET_DIGEST_KEY, DIGEST_KEY


def test_the_environment_server_accepts_the_recorded_identity(tmp_path):
    config = HarborTasksetConfig.model_validate(
        {
            "folder": str(tmp_path),
            "tasks": {"a": "1" * 64},
            "dataset_digest": "2" * 64,
            "dataset_toml_digest": "3" * 64,
        }
    )
    assert config.dataset_digest == "2" * 64
    assert TaskData.model_fields["ng_dataset_digest"].alias == DATASET_DIGEST_KEY
    data = TaskData.model_validate({DIGEST_KEY: "abc", DATASET_DIGEST_KEY: "def"})
    assert data.ng_dataset_digest == "def" and TaskData.model_validate({DIGEST_KEY: "abc"}).ng_dataset_digest is None
