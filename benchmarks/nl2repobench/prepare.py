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

"""Prepare the pinned NL2RepoBench benchmark dataset."""

from pathlib import Path


def prepare() -> Path:
    """Materialize private verifier assets and return the model-visible JSONL."""

    # Import lazily so cached evals stay runnable from Gym's base launcher environment without
    # pulling nl2repobench's preparation-only dependencies.
    from resources_servers.nl2repobench.prepare import prepare as prepare_nl2repobench

    _, jsonl_path = prepare_nl2repobench()
    return jsonl_path


if __name__ == "__main__":
    print(prepare())
