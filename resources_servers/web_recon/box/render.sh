#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Web render box (mcr.microsoft.com/playwright/python image, Chromium headless shell, the box has no network).
#   render.sh html <W> <H> <page.html> <out.png>        one page load at W x H (scripts run, 5 s virtual time): the
#                                                       screenshot, and "TEXT <base64 JSON>" of the visible text read
#                                                       from the same page state in an isolated world (render_html.py)
#   render.sh excalidraw <W> <H> <scene.json> <out.png> Excalidraw scene drawn to fit W x H by @excalidraw/utils 0.1.2,
#                                                       prints "TEXT <base64 JSON>" of the visible text elements
#   render.sh image <W> <H> <src.jpg> <out.png>         image stretched to W x H (references)
#   render.sh imagesize 0 0 <src.jpg> -                 prints SIZE <w> <h>
# Exit codes: 3 candidate error (message on stdout), 4 empty candidate, 5 browser gave no image, 124 timeout.
# Every exit code is the candidate's outcome: nothing the candidate wrote runs as a process of its own here.
set -u
MODE=$1 W=$2 H=$3 IN=$4 OUT=$5
HS=$(ls -d /ms-playwright/chromium_headless_shell-*/chrome-linux/headless_shell | head -1)
BOX=/opt/webbox
[ -s "$IN" ] || exit 4
run() {  # run <extra flag> <url>
  timeout 60 "$HS" --no-sandbox --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size="$W,$H" \
    --virtual-time-budget="${VTB:-5000}" --run-all-compositor-stages-before-draw --no-first-run --mute-audio \
    --disable-background-networking --disable-extensions "$1" "$2" 2>/dev/null
}
status() {  # status <url>: the text of #status after the page settles
  run --dump-dom "$1" | grep -o '<div id="status">[^<]*' | head -1 | sed 's/<div id="status">//'
}
R=$(mktemp -d /tmp/r.XXXX)
case $MODE in
  html)
    cp "$IN" "$R/index.html"
    timeout 90 python3 -I $BOX/render_html.py "$HS" "$W" "$H" "$R/index.html" "$OUT" || exit 5
    exit 0 ;;
  excalidraw)
    cp $BOX/exwrap.html $BOX/fonts.js $BOX/excalidraw-utils.min.js $BOX/inkvis.js "$R/"
    python3 -I -c 'import json, sys
s = json.load(open(sys.argv[1]))
assert isinstance(s, dict) and isinstance(s.get("elements"), list), "top-level object with an elements list required"
open(sys.argv[2], "w").write("window.SCENE = " + json.dumps(s) + ";\n")' "$IN" "$R/scene.js" > "$R/err.txt" 2>&1 \
      || { tail -c 1500 "$R/err.txt"; exit 3; }
    URL="file://$R/exwrap.html"
    # One browser run: the page puts the status and the PNG (data URL) in the DOM. Retry once with more virtual time.
    for budget in 5000 30000; do
      VTB=$budget run --dump-dom "$URL" > "$R/dom.html"
      ST=$(grep -o '<div id="status">[^<]*' "$R/dom.html" | head -1 | sed 's/<div id="status">//')
      [ "$ST" = PENDING ] || break
    done
    [ "$ST" = OK ] || { echo "${ST:-no status}" | tail -c 1500; exit 3; }
    python3 -I -c 'import base64, re, sys
m = re.search(r"<pre id=\"png\"[^>]*>data:image/png;base64,([A-Za-z0-9+/=]+)</pre>", open(sys.argv[1]).read())
open(sys.argv[2], "wb").write(base64.b64decode(m.group(1)))' "$R/dom.html" "$OUT" || exit 5
    [ -s "$OUT" ] || exit 5
    T=$(grep -o '<pre id="txt" hidden="">[A-Za-z0-9+/=]*' "$R/dom.html" | head -1 | sed 's/.*">//')
    echo "TEXT ${T:-none}"
    exit 0 ;;
  image|imagesize)
    cp $BOX/imgwrap.html "$R/"; cp "$IN" "$R/src.jpg"; URL="file://$R/imgwrap.html"
    if [ "$MODE" = imagesize ]; then W=800 H=600; status "$URL"; exit 0; fi ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
run --screenshot="$OUT" "$URL" >/dev/null
[ -s "$OUT" ] || exit 5
