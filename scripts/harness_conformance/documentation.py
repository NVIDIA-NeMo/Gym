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

"""Dependency-free helpers shared by local table generation and Fern publication."""

import os
import tempfile
from pathlib import Path


PAGE = Path("fern/versions/latest/pages/observability/harness-conformance.mdx")
BEGIN = "{/* BEGIN GENERATED TE TABLE */}"
END = "{/* END GENERATED TE TABLE */}"


def replace_block(original: str, block: str) -> str:
    """Replace exactly one generated block without changing surrounding reference text."""
    for text in (original, block):
        if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) >= text.index(END):
            raise ValueError("reference page needs exactly one ordered pair of generated-table markers")
    if not block.strip().startswith(BEGIN) or not block.strip().endswith(END):
        raise ValueError("documentation artifact must contain only the generated block")
    return original[: original.index(BEGIN)] + block.strip() + original[original.index(END) + len(END) :]


def atomic_write(path: Path, content: str) -> None:
    """Replace an output only after its full contents are available."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(content)
            handle.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
