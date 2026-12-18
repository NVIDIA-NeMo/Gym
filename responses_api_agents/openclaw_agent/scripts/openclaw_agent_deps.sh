#!/bin/bash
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
# Install openclaw_agent deps into $DEPS_DIR (mounted read-only at /agent_deps_mount):
# portable CPython + NeMo-Gym runtime deps + portable Node + the openclaw CLI on PATH.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PORTABLE_PYTHON_SH:-$SCRIPT_DIR/_portable_python.sh}"

: "${DEPS_DIR:?DEPS_DIR must be set}"
: "${NEMO_GYM_ROOT:?NEMO_GYM_ROOT must be set}"
NODE_VERSION="${NODE_VERSION:-24.22.3}"
# Node.js build; defaults to the host architecture. Override NODE_ARCH (e.g. linux-arm64) to cross-prepare.
if [ -z "${NODE_ARCH:-}" ]; then
    case "$(uname -m)" in
        x86_64) NODE_ARCH="linux-x64" ;;
        aarch64 | arm64) NODE_ARCH="linux-arm64" ;;
        *) echo "unsupported node architecture: $(uname -m)" >&2; exit 1 ;;
    esac
fi
# Match the AnyTerminal preset on task images with glibc 2.31.
OPENCLAW_SPEC="${OPENCLAW_SPEC:-openclaw@2026.6.11}"

install_portable_python
install_nemo_gym_deps

if [ "$("$DEPS_DIR/bin/node" --version 2>/dev/null || true)" != "v$NODE_VERSION" ]; then
    node_url="https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${NODE_ARCH}.tar.xz"
    echo "Downloading portable node: $node_url"
    curl -fsSL "$node_url" | tar xJ -C "$DEPS_DIR" --strip-components=1
fi

export PATH="$DEPS_DIR/bin:$PATH"
export PYTHONPATH="$NEMO_GYM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Installing openclaw ($OPENCLAW_SPEC)"
npm install -g --prefix "$DEPS_DIR" "$OPENCLAW_SPEC"

"$DEPS_DIR/bin/openclaw" --version
"$DEPS_DIR/bin/python3" -c "from responses_api_agents.openclaw_agent.app import OpenClawAgent; print('openclaw_agent OK')"

echo "openclaw_agent deps ready at $DEPS_DIR"
