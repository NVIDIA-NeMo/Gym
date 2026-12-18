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
"""Run only inside a disposable sandbox. No target CAD is available here."""

import math
import sys
from pathlib import Path

import cadquery as cq


def main() -> None:
    # Strict imports remain the default; opt in to the original training behavior.
    namespace = {"__name__": "__main__"}
    if "--preload-cq" in sys.argv:
        namespace["cq"] = cq
    code = Path("/sandbox/model.py").read_text()
    exec(compile(code, "model.py", "exec"), namespace)
    result = namespace.get("result")
    if isinstance(result, cq.Workplane):
        solids = [solid for value in result.vals() if isinstance(value, cq.Shape) for solid in value.Solids()]
        result = cq.Compound.makeCompound(solids)
    if not isinstance(result, cq.Shape) or not result.Solids() or not result.isValid():
        raise ValueError("Assign valid CadQuery solid geometry to result")
    volume = result.Volume()
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError("result must have positive finite volume")
    cq.exporters.export(result, "/sandbox/prediction.step")


if __name__ == "__main__":
    main()
