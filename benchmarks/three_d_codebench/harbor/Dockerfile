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
# Build the base with resources_servers/visual_coding_opencode/sandbox_image/Dockerfile.
ARG OPENCODE_IMAGE=visual-coding-opencode:local
FROM ${OPENCODE_IMAGE}
USER root
COPY blender-requirements.txt /tmp/blender-requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends \
      xz-utils libx11-6 libxfixes3 libxi6 libxkbcommon0 libxrender1 libxxf86vm1 \
      libsm6 libegl1 libgl1 libgl1-mesa-dri libgomp1 libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/* \
    && curl --fail --location --retry 3 https://download.blender.org/release/Blender5.0/blender-5.0.0-linux-x64.tar.xz -o /tmp/blender.tar.xz \
    && echo "9de96e81432afba9c0a715c7233f1eff616705b75226dc5d0fa2708ddfb0e525  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender /workspace \
    && tar -xJf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender && rm /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && /opt/blender/5.0/python/bin/python3.11 -m pip install --no-cache-dir --only-binary=:all: --no-deps --require-hashes -r /tmp/blender-requirements.txt \
    && blender --background --python-exit-code 1 --python-expr 'from scipy.spatial import ConvexHull; from skimage.measure import marching_cubes; from shapely import remove_repeated_points; from trimesh.convex import convex_hull' \
    && blender --version | grep -Fx 'Blender 5.0.0' \
    && test "$(/opt/opencode/bin/opencode --version)" = 1.17.11
WORKDIR /workspace
