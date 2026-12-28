#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PORTABLE_PYTHON_SH:-$SCRIPT_DIR/_portable_python.sh}"

: "${DEPS_DIR:?DEPS_DIR must be set}"
: "${NEMO_GYM_ROOT:?NEMO_GYM_ROOT must be set}"

NODE_VERSION="${NODE_VERSION:-22.15.0}"
# Node.js build; defaults to the host architecture. Override NODE_ARCH (e.g. linux-arm64) to cross-prepare.
if [ -z "${NODE_ARCH:-}" ]; then
    case "$(uname -m)" in
        x86_64) NODE_ARCH="linux-x64" ;;
        aarch64 | arm64) NODE_ARCH="linux-arm64" ;;
        *) echo "unsupported node architecture: $(uname -m)" >&2; exit 1 ;;
    esac
fi
OPENCODE_VERSION="${OPENCODE_VERSION:-1.17.8}"

install_portable_python
install_nemo_gym_deps

if [ ! -x "$DEPS_DIR/bin/node" ]; then
    node_url="https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${NODE_ARCH}.tar.xz"
    curl -fsSL "$node_url" | tar xJ -C "$DEPS_DIR" --strip-components=1
fi

export PATH="$DEPS_DIR/bin:$PATH"
case "$OPENCODE_VERSION" in
    2.*) package="@opencode/cli"; expected="opencode v$OPENCODE_VERSION" ;;
    *) package="opencode-ai"; expected="$OPENCODE_VERSION" ;;
esac
npm install -g --prefix "$DEPS_DIR" "$package@$OPENCODE_VERSION"
reported=$("$DEPS_DIR/bin/opencode" --version)
if [[ "$reported" != "$expected" ]]; then
    echo "Expected OpenCode $OPENCODE_VERSION, got $reported" >&2
    exit 1
fi
