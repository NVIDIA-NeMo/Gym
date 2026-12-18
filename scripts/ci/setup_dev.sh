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

gym_ci_setup_dev() {
    local setup_ci_dir
    local setup_dev_venv_dir
    local setup_python_version
    local setup_repo_root
    local setup_uv_cache_dir
    local setup_uv_bin_dir
    local setup_uv_install_url
    local setup_uv_installer
    local setup_uv_sync_args

    setup_ci_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    setup_repo_root="$(cd "${setup_ci_dir}/../.." && pwd)"
    setup_python_version="$(<"${setup_repo_root}/.python-version")"
    setup_uv_install_url="https://astral.sh/uv/0.13.8/install.sh"
    setup_uv_bin_dir="${setup_repo_root}/.cache/nemo-gym-ci/uv-0.13.8"
    setup_dev_venv_dir="${GYM_CI_DEV_VENV_DIR:-${setup_repo_root}/.venv}"
    if [[ "${setup_dev_venv_dir}" != /* || "${setup_dev_venv_dir}" == "/" ]]; then
        echo "GYM_CI_DEV_VENV_DIR must be an absolute non-root path: ${setup_dev_venv_dir}" >&2
        return 2
    fi

    cd "${setup_repo_root}"
    if command -v uv >/dev/null 2>&1 && [[ "$(uv --version | awk '{print $2}')" == "0.13.8" ]]; then
        # uv is already present at the pinned version (the baked CI image, or a
        # runner/image that ships it): do not download or install anything.
        # In the container (NEMO_GYM_CONTAINER=1) resolve from the pre-populated
        # cache offline; elsewhere resolve from the package index.
        if [[ "${NEMO_GYM_CONTAINER:-}" == "1" ]]; then
            setup_uv_sync_args=(--offline)
        else
            setup_uv_sync_args=()
        fi
    else
        # Online environment (e.g. GitHub Actions) without the pinned uv: download
        # it and let it resolve from the package index as before.
        (
            setup_uv_installer="$(mktemp)"
            trap 'rm -f -- "${setup_uv_installer}"' EXIT
            curl -LsSf --retry 5 --retry-all-errors --retry-max-time 300 \
                --connect-timeout 30 --max-time 120 \
                --output "${setup_uv_installer}" "${setup_uv_install_url}" || exit "$?"
            env UV_UNMANAGED_INSTALL="${setup_uv_bin_dir}" sh "${setup_uv_installer}"
        )
        export PATH="${setup_uv_bin_dir}:${PATH}"
        test "$(uv --version | awk '{print $2}')" = "0.13.8"
        setup_uv_sync_args=()
    fi
    # Resolve uv's default when the CI provider did not supply a cache directory, then export the
    # same path for nested per-server installs.
    setup_uv_cache_dir="$(uv cache dir)"
    mkdir -p "${setup_uv_cache_dir}"
    setup_uv_cache_dir="$(cd "${setup_uv_cache_dir}" && pwd -P)"
    export UV_CACHE_DIR="${setup_uv_cache_dir}"
    # Fail before sync can silently repair a stale lockfile that the container
    # rejects with --locked. Use the same pinned uv and offline policy as sync.
    uv lock --check "${setup_uv_sync_args[@]}"
    if [[ ! -x "${setup_dev_venv_dir}/bin/python" ]]; then
        uv venv --python "${setup_python_version}" "${setup_dev_venv_dir}"
    fi
    UV_PROJECT_ENVIRONMENT="${setup_dev_venv_dir}" uv sync --extra dev "${setup_uv_sync_args[@]}"
    # Keep the original Actions contract: callers run the environment's commands directly.
    # shellcheck disable=SC1091
    source "${setup_dev_venv_dir}/bin/activate"
}

gym_ci_setup_dev
unset -f gym_ci_setup_dev
