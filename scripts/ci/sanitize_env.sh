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

gym_ci_sanitize_environment() {
    if [[ "$#" -ne 1 ]]; then
        echo "usage: gym_ci_sanitize_environment lint|core|server" >&2
        return 2
    fi

    case "$1" in
        lint)
            # CI lint always runs every configured hook.
            unset SKIP
            ;;
        core)
            # Keep test discovery, configuration, and imports rooted in this checkout.
            unset GYM_CI_DEV_VENV_DIR NEMO_GYM_EXTRA_ROOTS NEMO_GYM_CONFIG_DICT NEMO_GYM_CONFIG_DICT_FILE PYTHONPATH
            ;;
        server)
            # Keep discovery, installation mode, Python import behavior, and nested pytest
            # selection provider-neutral.
            unset GYM_CI_DEV_VENV_DIR NEMO_GYM_EXTRA_ROOTS NEMO_GYM_CONFIG_DICT NEMO_GYM_CONFIG_DICT_FILE
            unset NEMO_GYM_ALLOW_PRERELEASE
            unset PYTHONPATH PYTHONSAFEPATH PYTEST_ADDOPTS
            ;;
        *)
            echo "unknown Gym CI stage: $1" >&2
            return 2
            ;;
    esac
}
