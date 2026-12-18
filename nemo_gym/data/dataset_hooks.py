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
"""Load environment-owned dataset hooks selected by trusted training configuration."""

import importlib
import sys
from functools import cache
from pathlib import Path
from types import ModuleType


@cache
def load_dataset_hooks(module_name: str) -> ModuleType:
    """Load validation, sampling, and sampled-input hooks from an installed environment.

    The module comes from operator configuration, never a task row. Resources
    components live beside the installed ``nemo_gym`` package in a Gym checkout.
    Hooks must not import a training framework or render during module import.
    """
    if not module_name or any(not part.isidentifier() for part in module_name.split(".")):
        raise ValueError("Dataset hooks require a dotted Python module name")
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.append(root)
    module = importlib.import_module(module_name)
    for name in ("validate_data_config", "dataloader_kwargs", "materialize_examples"):
        if not callable(getattr(module, name, None)):
            raise ValueError(f"Dataset hooks module {module_name!r} must export {name}()")
    return module
