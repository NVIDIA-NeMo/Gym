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
