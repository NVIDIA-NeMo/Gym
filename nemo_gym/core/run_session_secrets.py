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

"""The environment variables that carry the secrets servers sign their sessions with for one run, and the run's token.

A server that signs its sessions with a secret made for the run keeps it in its process environment
(``run_session_secret`` in ``nemo_gym.server_runtime.base_server``), so its uvicorn workers inherit it, and so does
every other process the server starts. An Environment Server keeps the secret that signs its episode tokens there too
(``nemo_gym.server_runtime.episode_tokens``). Every server also inherits the run's token (``nemo_gym.core.run_token``),
which its orchestration routes can require. A sandbox provider that passes its own environment on to the code it runs
drops these variables first.
"""

from collections.abc import Mapping

from nemo_gym.core.run_token import RUN_TOKEN_ENV


# Each server's variable is this prefix and a hash of the server's name.
RUN_SESSION_SECRET_ENV_PREFIX = "NEMO_GYM_RUN_SESSION_SECRET_"
# The secret that signs a server run's episode tokens. Its workers inherit it from the main process.
EPISODE_TOKEN_SECRET_ENV = "NEMO_GYM_EPISODE_TOKEN_SECRET"


def without_run_session_secrets(environ: Mapping[str, str]) -> dict[str, str]:
    """A copy of ``environ`` without the variables that carry run session secrets, the episode tokens' secret or the
    run's token."""
    return {
        name: value
        for name, value in environ.items()
        if not name.startswith(RUN_SESSION_SECRET_ENV_PREFIX) and name not in (EPISODE_TOKEN_SECRET_ENV, RUN_TOKEN_ENV)
    }
