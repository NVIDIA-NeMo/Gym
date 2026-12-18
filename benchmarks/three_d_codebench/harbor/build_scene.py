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
"""Run the submission in a disposable Blender process and export only the active scene."""

import runpy
import sys
from pathlib import Path

import bpy


if __name__ == "__main__":
    scene_path = Path.cwd() / "scene.blend"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    runpy.run_path(sys.argv[sys.argv.index("--") + 1], run_name="__main__")
    bpy.data.libraries.write(str(scene_path), {bpy.context.scene})
