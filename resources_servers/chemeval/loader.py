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
"""Load the bundled scorer or an explicitly configured replacement."""

import importlib.util
from pathlib import Path
from types import ModuleType


def load_grader(path: str) -> ModuleType:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"ChemEval scorer missing: {source}. Restore the bundled grading.py or correct grader_path."
        )
    spec = importlib.util.spec_from_file_location("chemeval_local_grading", source)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load ChemEval Python scorer: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "grade", None)):
        raise ValueError("ChemEval scorer must export a callable grade function")
    return module
