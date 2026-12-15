#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build the web box archive (config web_archive): render.sh, render_html.py, the visible text scripts and the page wrappers from this
# directory, the @excalidraw/utils 0.1.2 browser bundle (MIT), and the Virgil and Cascadia fonts from the
# @excalidraw/utils 0.1.8 package assets (OFL), both fetched from the npm registry and checked against their SHA256.
# The server unpacks the archive under /opt in each sandbox.
#   bash build_webbox.sh <out .tgz>
set -euo pipefail
OUT=$(realpath "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fetch() {  # fetch <version> <sha256>
  curl -fsSL "https://registry.npmjs.org/@excalidraw/utils/-/utils-$1.tgz" -o "$T/utils-$1.tgz"
  echo "$2  $T/utils-$1.tgz" | sha256sum -c --quiet
  mkdir -p "$T/u$1" && tar -xzf "$T/utils-$1.tgz" -C "$T/u$1"
}
fetch 0.1.2 a8ba6c462d04d6e2e17fee3f9495409be89bbce0e73df0acc326b26526270e22
fetch 0.1.8 b9d74fd1c9c6cbef88c9cf7ede4fe926832a472f2da95f5c6e6c3c0244097a1b
B=$T/webbox
mkdir -p "$B"
cp "$HERE"/render.sh "$HERE"/render_html.py "$HERE"/vistext.js "$HERE"/inkvis.js "$HERE"/htmlink.js "$HERE"/exwrap.html \
  "$HERE"/imgwrap.html "$B/"
cp "$T"/u0.1.2/package/dist/excalidraw-utils.min.js "$T"/u0.1.2/package/dist/excalidraw-utils.min.js.LICENSE.txt "$B/"
python3 -I - "$T/u0.1.8/package/dist/prod/assets" "$B/fonts.js" <<'PY'
import base64
import sys

fonts = {"Virgil": "Virgil.ttf", "Cascadia": "Cascadia Code.ttf"}
with open(sys.argv[2], "w") as f:
    f.write("window.EX_FONTS = {\n")
    for family, name in fonts.items():
        data = base64.b64encode(open(f"{sys.argv[1]}/{name}", "rb").read()).decode()
        f.write(f'  "{family}": "data:font/ttf;base64,{data}",\n')
    f.write("};\n")
PY
chmod +x "$B/render.sh"
tar -C "$T" -czf "$OUT" webbox
sha256sum "$OUT"
