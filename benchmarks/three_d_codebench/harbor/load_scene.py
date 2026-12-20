# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append the submitted geometry to the publisher's clean render scene."""

from pathlib import Path

import bpy


if __name__ == "__main__":
    with bpy.data.libraries.load(str(Path(__file__).with_name("scene.blend"))) as (source, target):
        if len(source.scenes) != 1:
            raise ValueError("Expected one submitted scene")
        target.scenes = source.scenes

    # Keep object hierarchies and materials without adopting the submitted compositor or render settings.
    submitted = target.scenes[0].collection
    destination = bpy.context.scene.collection
    for child in submitted.children:
        destination.children.link(child)
    for obj in submitted.objects:
        destination.objects.link(obj)
