# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runs inside Blender after the candidate script, in the build sandbox: saves the candidate's scene. A second, fresh
sandbox renders the saved file with Python auto-execution disabled (box_render.py)."""

import bpy


bpy.ops.wm.save_as_mainfile(filepath="/workspace/out/scene.blend", compress=True)
