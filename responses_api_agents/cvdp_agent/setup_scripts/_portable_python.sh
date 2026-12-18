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
# Shared helper for a relocatable CPython under $DEPS_DIR.
set -euo pipefail

# Keep pip from satisfying deps from the host user site.
export PYTHONNOUSERSITE=1

# Keep this aligned with the repo's pyproject.toml requires-python floor.
PYTHON_VERSION="${PYTHON_VERSION:-3.13.15}"
PBS_RELEASE="${PBS_RELEASE:-20260807}"
case "$(uname -m)" in
    x86_64) DEFAULT_ARCH="x86_64-unknown-linux-gnu" ;;
    aarch64 | arm64) DEFAULT_ARCH="aarch64-unknown-linux-gnu" ;;
    *) echo "unsupported portable python architecture: $(uname -m)" >&2; exit 1 ;;
esac
ARCH="${ARCH:-$DEFAULT_ARCH}"

install_portable_python() {
    if [ -x "$DEPS_DIR/bin/python3" ]; then
        echo "Portable python already present at $DEPS_DIR/bin/python3"
        return 0
    fi
    local url="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_RELEASE}/cpython-${PYTHON_VERSION}+${PBS_RELEASE}-${ARCH}-install_only.tar.gz"
    echo "Downloading portable python: $url"
    # Tarball extracts to python/{bin,lib}.
    curl -fsSL "$url" | tar xz -C "$DEPS_DIR" --strip-components=1
    "$DEPS_DIR/bin/python3" -m pip install --upgrade pip
}

install_nemo_gym_deps() {
    if [ -n "${NEMO_GYM_WHEEL:-}" ]; then
        echo "Installing NeMo-Gym deps from wheel $NEMO_GYM_WHEEL"
        "$DEPS_DIR/bin/python3" -m pip install "$NEMO_GYM_WHEEL"
    else
        echo "Installing NeMo-Gym deps from $NEMO_GYM_ROOT"
        "$DEPS_DIR/bin/python3" -m pip install "$NEMO_GYM_ROOT"
    fi
}
