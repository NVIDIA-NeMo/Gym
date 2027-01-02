# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Render box for blender_video: Blender 5.2.5 LTS portable (Linux x64, sha256 checked against download.blender.org),
# Cycles on CPU, no GPU and no display. Build context: a directory holding the unpacked blender-5.2.5-linux-x64/.
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates xz-utils libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libegl1 \
        libxkbcommon0 libsm6 libice6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY blender-5.2.5-linux-x64 /opt/blender
RUN /opt/blender/blender -b --factory-startup --python-expr "import bpy; print('BLENDER_OK', bpy.app.version_string)" \
    | grep BLENDER_OK
WORKDIR /workspace
