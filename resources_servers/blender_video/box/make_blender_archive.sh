#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the Blender archive the server uploads into each sandbox when the sandbox image has no Blender (config
# blender_archive). For a plain image such as python:3.12-slim (Debian bookworm, no X libraries): trims what a CPU
# Cycles render never loads, and adds the X and GL libraries Blender links against under xlib/, copied from an image
# built from sandbox_image/Dockerfile (same Debian release). The server puts xlib/ on LD_LIBRARY_PATH.
#   bash make_blender_archive.sh <unpacked blender-X.Y.Z-linux-x64 dir> <image built from sandbox_image/> <out .tar.gz>
set -euo pipefail
SRC=$1 IMAGE=$2 OUT=$3
STAGE=$(mktemp -d)
C=""
trap 'rm -rf "$STAGE"; [ -z "$C" ] || docker rm -f "$C" >/dev/null' EXIT
ST=$STAGE/blender
mkdir -p "$ST"
cp -a "$SRC/." "$ST/"
V=$(basename "$(find "$ST" -maxdepth 1 -type d -name '[0-9]*.[0-9]*' | head -1)")
rm -f "$ST/$V"/python/lib/libpython3*.a "$ST/$V"/python/lib/python3*/config-*/libpython3*.a
rm -f "$ST"/lib/libOpenImageDenoise_device_cuda.so* "$ST"/lib/libOpenImageDenoise_device_hip.so*  # GPU denoisers
rm -rf "$ST/$V/datafiles/locale"
mkdir -p "$ST/xlib"
C=$(docker create "$IMAGE")
for l in libGL.so.1 libGLX.so.0 libGLdispatch.so.0 libICE.so.6 libSM.so.6 libX11.so.6 libXau.so.6 libXdmcp.so.6 \
         libXext.so.6 libXfixes.so.3 libXi.so.6 libXrender.so.1 libxcb.so.1 libxkbcommon.so.0; do
  docker cp -L "$C:/lib/x86_64-linux-gnu/$l" "$ST/xlib/$l"
done
tar -C "$STAGE" -cf - blender | gzip -6 > "$OUT"
sha256sum "$OUT"
