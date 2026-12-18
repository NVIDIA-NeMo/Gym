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
# Install Terminus-2 deps into $DEPS_DIR for anyterminal_agent.
set -euo pipefail
set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${PORTABLE_PYTHON_SH:-$SCRIPT_DIR/_portable_python.sh}"

: "${DEPS_DIR:?DEPS_DIR must be set}"
: "${NEMO_GYM_ROOT:?NEMO_GYM_ROOT must be set}"

TERMINUS_REQ="$NEMO_GYM_ROOT/responses_api_agents/terminus_2_agent/requirements.txt"
HARBOR_SPEC="${HARBOR_SPEC:-$(sed -n 's/^harbor @ //p' "$TERMINUS_REQ")}"
: "${HARBOR_SPEC:?could not read the Harbor pin from $TERMINUS_REQ}"

install_portable_python
install_nemo_gym_deps

echo "Installing Harbor Terminus-2 ($HARBOR_SPEC)"
"$DEPS_DIR/bin/python3" -m pip install "$HARBOR_SPEC"
"$DEPS_DIR/bin/python3" -c \
    "from harbor.agents.terminus_2.terminus_2 import Terminus2; print(Terminus2.name())"

echo "terminus_2_agent deps ready at $DEPS_DIR"
