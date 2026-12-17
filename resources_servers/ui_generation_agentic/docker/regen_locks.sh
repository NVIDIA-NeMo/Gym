#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Regenerate docker/<stack>/package-lock.json from the package.json heredoc in docker/<stack>.Dockerfile.
#
# The manifest lives only inside the Dockerfile; this script extracts it, resolves the tree with npm
# (no install) against the public registry and writes the lock back. The committed lock seeds the run, so
# only entries the manifest no longer satisfies are re-resolved. tests/unit_tests/tooling/test_ui_generation_locks.py
# checks the result.
#   usage: regen_locks.sh [ui-next|ui-vite ...]   (default: both)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
stacks=("$@"); [ ${#stacks[@]} -eq 0 ] && stacks=(ui-next ui-vite)
for stack in "${stacks[@]}"; do
  df=$HERE/$stack.Dockerfile
  [ -f "$df" ] || { echo "unknown stack: $stack" >&2; exit 1; }
  work=$(mktemp -d "${TMPDIR:-/tmp}/regen-$stack.XXXXXX")
  trap 'rm -rf "$work"' EXIT
  awk "/<<'EOF' \/app\/package.json\$/{on=1; next} on && /^EOF\$/{exit} on" "$df" > "$work/package.json"
  [ -s "$work/package.json" ] || { echo "$stack: no package.json heredoc in $df" >&2; exit 1; }
  cp "$HERE/$stack/package-lock.json" "$work/"
  (cd "$work" && npm install --package-lock-only --legacy-peer-deps --ignore-scripts --no-audit --no-fund \
    --loglevel=error --registry=https://registry.npmjs.org/)
  cp "$work/package-lock.json" "$HERE/$stack/package-lock.json"
  rm -rf "$work"; trap - EXIT
  echo "$stack: package-lock.json regenerated"
done
