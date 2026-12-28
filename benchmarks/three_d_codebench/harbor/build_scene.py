# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
