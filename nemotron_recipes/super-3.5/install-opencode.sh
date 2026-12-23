#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Installs OpenCode inside a SWE-bench sandbox from your local copy (OPENCODE_DIR, mounted
# read-only at /opt/opencode) instead of downloading it, so it also works in task images
# without curl. Gym's OpenCode agent runs it before each task:
#
#   bash install-opencode.sh --binary <path>                              # Verified, Multilingual
#   bash install-opencode.sh --glibc-binary <path> --musl-binary <path>   # Pro (some images are Alpine)
#
# Same result as OpenCode's own installer with --binary: the binary in ~/.opencode/bin.

set -eu

glibc= musl=
while [ $# -gt 0 ]; do
    case "$1" in
        --binary | --glibc-binary) glibc=$2; shift 2 ;;
        --musl-binary) musl=$2; shift 2 ;;
        *) echo "install-opencode.sh: unknown option $1" >&2; exit 1 ;;
    esac
done

binary=$glibc
if [ -n "$musl" ] && { [ -f /etc/alpine-release ] || ldd --version 2>&1 | grep -qi musl; }; then
    binary=$musl
fi
[ -f "$binary" ] || { echo "install-opencode.sh: $binary not found; is OPENCODE_DIR set?" >&2; exit 1; }

mkdir -p "$HOME/.opencode/bin"
cp "$binary" "$HOME/.opencode/bin/opencode"
chmod 755 "$HOME/.opencode/bin/opencode"
echo "Installed OpenCode from $binary"
