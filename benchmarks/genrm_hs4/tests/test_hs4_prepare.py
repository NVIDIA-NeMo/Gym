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
"""Preprocessed HS4 download test."""

from pathlib import Path
from unittest.mock import patch

from benchmarks.genrm_hs4.prepare import prepare
from resources_servers.genrm_eval.preferences import validate_metadata


def test_download_configuration(tmp_path: Path) -> None:
    output = tmp_path / "prepared.jsonl"
    with patch("benchmarks.genrm_hs4.prepare.download_prepared_dataset", return_value=output) as download:
        assert prepare(str(output)) == output
    download.assert_called_once_with(
        "genrm_hs4", "0.1.0", "hs4_validation.jsonl", str(output), validate_metadata=validate_metadata
    )
