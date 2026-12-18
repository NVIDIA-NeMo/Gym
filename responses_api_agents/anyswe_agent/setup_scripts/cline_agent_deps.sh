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
# Install cline_agent deps into $DEPS_DIR: portable Node + the cline CLI on PATH.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_portable_python.sh"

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
# Keep in sync with cline_version in responses_api_agents/cline_agent/configs/cline_agent.yaml.
CLINE_VERSION="${CLINE_VERSION:-3.0.55}"

install_portable_python
install_nemo_gym_deps

if [ ! -x "$DEPS_DIR/bin/node" ]; then
    node_url="https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-${NODE_ARCH}.tar.xz"
    curl -fsSL "$node_url" | tar xJ -C "$DEPS_DIR" --strip-components=1
fi

export PATH="$DEPS_DIR/bin:$PATH"
npm install -g --prefix "$DEPS_DIR" "cline@${CLINE_VERSION}"
# Without the opt-out, even `--version` ends by spawning a detached `npm update -g cline` against
# $DEPS_DIR, which would unpin the bundle the sandbox mounts.
CLINE_NO_AUTO_UPDATE=1 "$DEPS_DIR/bin/cline" --version
