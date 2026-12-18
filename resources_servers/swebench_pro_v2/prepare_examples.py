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
"""Stage the offline tool for the five committed public smoke inputs."""

from pathlib import Path

from benchmarks.swebench.pro_v2 import prepare as pro_v2


EXAMPLE_FPATH = Path(__file__).parent / "data" / "example.jsonl"


def is_prepared_data_current(fpath: str | Path) -> bool:
    """The committed inputs need the same pinned offline tool as the full benchmark."""
    return Path(fpath).resolve() == EXAMPLE_FPATH.resolve() and pro_v2.RIPGREP_FPATH.is_file()


def prepare() -> Path:
    """Keep the committed task inputs and stage their network-free search tool."""
    if not EXAMPLE_FPATH.is_file():
        raise FileNotFoundError(f"Missing committed SWE-bench Pro V2 examples: {EXAMPLE_FPATH}")
    pro_v2.fetch_ripgrep()
    return EXAMPLE_FPATH
