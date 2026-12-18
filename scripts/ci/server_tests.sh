#!/usr/bin/env bash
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

set -euo pipefail

if [[ "$#" -ne 2 ]]; then
    echo "usage: $0 SHARD_INDEX NUM_SHARDS" >&2
    exit 2
fi

readonly shard_index="$1"
readonly num_shards="$2"
ci_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly ci_dir
repo_root="$(cd "${ci_dir}/../.." && pwd)"
readonly repo_root

if [[ ! "${shard_index}" =~ ^[0-9]+$ ]]; then
    echo "SHARD_INDEX must be a non-negative integer: ${shard_index}" >&2
    exit 2
fi
if [[ ! "${num_shards}" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_SHARDS must be a positive integer: ${num_shards}" >&2
    exit 2
fi
if ((shard_index >= num_shards)); then
    echo "SHARD_INDEX (${shard_index}) must be less than NUM_SHARDS (${num_shards})" >&2
    exit 2
fi
if [[ -n "${GYM_CI_UV_VENV_DIR:-}" ]]; then
    if [[ "${GYM_CI_UV_VENV_DIR}" != /* || "${GYM_CI_UV_VENV_DIR}" == "/" ]]; then
        echo "GYM_CI_UV_VENV_DIR must be an absolute non-root path: ${GYM_CI_UV_VENV_DIR}" >&2
        exit 2
    fi
fi

cd "${repo_root}"
# shellcheck source=scripts/ci/sanitize_env.sh
source "${ci_dir}/sanitize_env.sh"
gym_ci_sanitize_environment server
unset -f gym_ci_sanitize_environment
# shellcheck source=scripts/ci/test_worker_env.sh
source "${ci_dir}/test_worker_env.sh"
driver_venv_dir=""
if [[ -n "${GYM_CI_UV_VENV_DIR:-}" ]]; then
    driver_venv_dir="${GYM_CI_UV_VENV_DIR%/}/.driver-venv"
    export GYM_CI_DEV_VENV_DIR="${driver_venv_dir}"
fi
# shellcheck source=scripts/ci/setup_dev.sh
source "${ci_dir}/setup_dev.sh"
# Nested pytest processes inherit this through ng_test_all even when Slurm provides no TTY.
export PY_COLORS=1
ng_test_all_args=(
    "+fail_on_total_and_test_mismatch=true"
    "+delete_venvs_after_each_test=true"
    "+uv_cache_dir=${UV_CACHE_DIR}"
)
if [[ -n "${GYM_CI_UV_VENV_DIR:-}" ]]; then
    # A provider-supplied fast venv root may be on a different filesystem from the persistent
    # package cache. Avoid cross-device hardlink attempts and keep cache files immutable.
    export UV_LINK_MODE=copy
    ng_test_all_args+=("+uv_venv_dir=${GYM_CI_UV_VENV_DIR}")
fi
if [[ -n "${driver_venv_dir}" ]]; then
    test_status=0
    python "${ci_dir}/server_test_workers.py" "${shard_index}" "${num_shards}" "${ng_test_all_args[@]}" || test_status=$?
    if ! rm -rf -- "${driver_venv_dir}"; then
        echo "Failed to remove Gym CI driver venv: ${driver_venv_dir}" >&2
        if [[ "${test_status}" -eq 0 ]]; then
            test_status=1
        fi
    fi
    exit "${test_status}"
fi
exec python "${ci_dir}/server_test_workers.py" "${shard_index}" "${num_shards}" "${ng_test_all_args[@]}"
