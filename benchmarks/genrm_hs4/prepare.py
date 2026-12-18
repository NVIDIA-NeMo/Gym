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
"""Download preprocessed HS4 evaluation tasks."""

from pathlib import Path

from resources_servers.genrm_eval.preferences import validate_metadata
from resources_servers.genrm_eval.prepare import download_prepared_dataset


OUTPUT = Path(__file__).parent / "data/hs4_validation.jsonl"


def prepare(output_fpath: Path | str = OUTPUT, version: str = "0.1.0") -> Path:
    return download_prepared_dataset(
        "genrm_hs4", version, OUTPUT.name, output_fpath, validate_metadata=validate_metadata
    )


if __name__ == "__main__":
    print(prepare())
