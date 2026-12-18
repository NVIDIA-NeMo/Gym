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
#
#SBATCH --output=slurm-logs/%j-%x.log
#SBATCH --job-name=synclaw-build_vllm_router_wheel

# Build a patched vllm-router wheel inside the vLLM container.
#
# Why we do not just `uv pip install vllm-router`:
#   The released router resets every worker's in-flight load counter from the
#   registry health checker (every 10 health-check cycles). The cache-aware
#   policy uses those counters to decide when to abandon prefix affinity for
#   shortest-queue routing, so the reset makes a saturated worker look idle and
#   requests keep piling onto it.
#     bug: https://github.com/vllm-project/router/issues/197
#     fix: https://github.com/vllm-project/router/pull/216 (unmerged upstream)
#
# BioNeMo-SynClaw also needs the adjacent compatibility patch: accept reasoning_effort=xhigh and max
# and strip synthetic DP-rank suffixes when forwarding
# metadata requests such as /v1/models. Keep this build self-contained so the
# BioNeMo-SynClaw-specific patch does not affect other benchmarks' router builds.
#
# Submit from the Gym root (or set REPO_ROOT) on a CPU partition:
#   mkdir -p slurm-logs
#   CONTAINER=/path/to/vllm.sqsh OUTPUT_DIR=/path/to/router-build \
#     sbatch --account=... --partition=cpu --nodes=1 --ntasks=1 \
#       --cpus-per-task=16 environments/synclaw/build_vllm_router_wheel.sh
# Install OUTPUT_DIR/wheels/*.whl in the router runtime before allocating GPUs.
# source.commit and source.patch record the exact source used for the wheel.

set -euo pipefail

: "${CONTAINER:?set CONTAINER to the .sqsh image}"
repo_root=${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}
OUTPUT_DIR=${OUTPUT_DIR:-$repo_root/results/synclaw_vllm_router}
VLLM_ROUTER_GIT_URL=https://github.com/bxyu-nvidia/router
# See the PR stack at https://github.com/bxyu-nvidia/router/pull/3
VLLM_ROUTER_COMMIT=e7dda77989fc75d878da8071031de58e519d2415
RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-1.95.0}
# Load-accounting unit tests from the fix. Compiling the test binary roughly
# doubles the job, so it is opt-out.
RUN_TESTS=${RUN_TESTS:-1}

mkdir -p "$OUTPUT_DIR" slurm-logs
cp "$repo_root/environments/synclaw/vllm_router_compat.patch" "$OUTPUT_DIR/source.patch"

srun --nodes=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_ON_NODE:-16}" \
    --container-image="$CONTAINER" \
    --container-mounts="$OUTPUT_DIR:/out" \
    --no-container-mount-home \
    bash -s <<INNER_BUILD
set -xeuo pipefail

echo ">>> Container baseline"
head -3 /etc/os-release
uname -m
python3 -VV
(uv pip show --system vllm-router 2>/dev/null || pip3 show vllm-router 2>/dev/null || echo "vllm-router not installed in base image")

# ldconfig segfaults in this image on 64K-page aarch64 kernels, so
# the libc-bin dpkg trigger fails and apt returns non-zero even though every
# package unpacked and configured fine. Ubuntu's glibc searches the multiarch
# dirs without ld.so.cache, so a stale cache is harmless here; check that the
# toolchain we asked for actually landed instead of trusting apt's exit code.
apt_install() {
    apt-get install -y --no-install-recommends "\$@" \
        || { echo ">>> apt exited non-zero, re-running dpkg --configure"; dpkg --configure -a || true; }
}
require() {
    local missing=0
    for item in "\$@"; do
        if [[ "\$item" == /* ]]; then
            [[ -e "\$item" ]] || { echo "MISSING FILE: \$item" >&2; missing=1; }
        else
            command -v "\$item" > /dev/null || { echo "MISSING BINARY: \$item" >&2; missing=1; }
        fi
    done
    return "\$missing"
}

# protobuf-compiler: opentelemetry-otlp's grpc-tonic feature runs protoc at build time.
# libssl-dev/pkg-config: openssl-sys needs the headers. libzmq is vendored by zmq-sys.
apt-get update
apt_install build-essential pkg-config libssl-dev protobuf-compiler curl git ca-certificates
require cc c++ pkg-config protoc curl git /usr/include/openssl/ssl.h
rm -rf /var/lib/apt/lists/*

# Cargo needs tens of GB of scratch; fall back to the mounted output dir when
# the container's writable layer is small.
build_root=/tmp/vllm-router-build
mkdir -p "\$build_root"
avail_kb=\$(df -Pk "\$build_root" | awk 'NR == 2 {print \$4}')
if (( avail_kb < 25000000 )); then
    echo ">>> /tmp has only \$((avail_kb / 1024)) MiB free, building under /out instead"
    build_root=/out/build
    rm -rf "\$build_root"
    mkdir -p "\$build_root"
fi
export CARGO_HOME="\$build_root/cargo"
export RUSTUP_HOME="\$build_root/rustup"
export CARGO_TARGET_DIR="\$build_root/target"
export PATH="\$CARGO_HOME/bin:\$PATH"
# Reproducible CI-style builds; incremental only helps repeated local builds.
export CARGO_INCREMENTAL=0

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN"
rustc --version
cargo --version

src="\$build_root/router"
rm -rf "\$src"
mkdir -p "\$src"
cd "\$src"
git init -q
git remote add origin "$VLLM_ROUTER_GIT_URL"
git fetch --depth 1 origin "$VLLM_ROUTER_COMMIT"
git checkout -q FETCH_HEAD
test "\$(git rev-parse HEAD)" = "$VLLM_ROUTER_COMMIT"
echo ">>> Building vllm-router at \$(git rev-parse HEAD)"
git rev-parse HEAD > /out/source.commit
git apply /out/source.patch
git diff --check
git diff > /out/source.patch

if [[ "$RUN_TESTS" == "1" ]]; then
    cargo test --lib -- \
        core::worker::tests::test_worker_load_guard \
        core::worker::tests::test_decrement_at_zero_clamps \
        core::worker::tests::test_load_guard \
        core::worker_registry::tests::test_health_checker_preserves
fi

# Build in a throwaway venv seeded from the container's own interpreter, so the
# extension module matches the Python that will run vllm-router at eval time
# without mutating the image's system site-packages.
buildenv="\$build_root/buildenv"
rm -rf "\$buildenv"
uv venv --python "\$(command -v python3)" "\$buildenv"
VIRTUAL_ENV="\$buildenv" uv pip install setuptools wheel setuptools-rust build
rm -rf dist
"\$buildenv/bin/python" -m build --wheel --no-isolation --outdir dist

mkdir -p /out/wheels
cp dist/*.whl /out/wheels/
ls -la /out/wheels

echo ">>> Smoke test: install the freshly built wheel and start the router"
uv pip install --system --force-reinstall /out/wheels/*.whl
python3 -c "import vllm_router_rs; print('vllm_router_rs import OK')"
vllm-router --help > /dev/null && echo "vllm-router --help OK"

# The PR does not bump the version, so pip metadata cannot tell a patched router
# from the stock 0.1.15 wheel. The compiled extension can: upstream carries the
# periodic-reset log line, and only the fix carries the clamped-decrement warning.
router_so=\$(python3 -c "import vllm_router_rs; print(vllm_router_rs.__file__)")
if grep -aqF "Resetting worker loads (cycle" "\$router_so"; then
    echo "ERROR: installed vllm-router still resets worker loads periodically" >&2
    exit 1
fi
if ! grep -aqF "Attempted to decrement load counter that is already at 0" "\$router_so"; then
    echo "ERROR: installed vllm-router is missing the #216 load-guard changes" >&2
    exit 1
fi
echo ">>> vllm-router binary carries vllm-project/router#216"
uv pip show --system vllm-router

# The low-disk fallback puts build_root under the bind-mounted /out, where a
# rustup toolchain, the cargo registry and both target profiles would otherwise
# outlive the job on shared storage. Clean unconditionally; the wheel is already copied.
rm -rf "\$build_root"

echo ">>> Wheel build complete"
INNER_BUILD
