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

import os

import pytest

from nemo_gym.core.run_session_secrets import RUN_SESSION_SECRET_ENV_PREFIX, without_run_session_secrets
from nemo_gym.core.run_token import RUN_TOKEN_ENV
from nemo_gym.server_runtime.episode_tokens import EPISODE_TOKEN_SECRET_ENV, episode_token_secret


def test_without_run_session_secrets_drops_only_their_variables() -> None:
    environ = {
        "PATH": "/usr/bin",
        RUN_SESSION_SECRET_ENV_PREFIX + "0123456789ABCDEF": "secret",
        "NEMO_GYM_RUN_SESSION": "not a secret variable",
    }

    assert without_run_session_secrets(environ) == {
        "PATH": "/usr/bin",
        "NEMO_GYM_RUN_SESSION": "not a secret variable",
    }
    # A copy: the mapping it reads keeps them.
    assert environ[RUN_SESSION_SECRET_ENV_PREFIX + "0123456789ABCDEF"] == "secret"


def test_without_run_session_secrets_drops_the_runs_token() -> None:
    environ = {"PATH": "/usr/bin", RUN_TOKEN_ENV: "the-token", RUN_TOKEN_ENV + "_NOT": "kept"}

    assert without_run_session_secrets(environ) == {"PATH": "/usr/bin", RUN_TOKEN_ENV + "_NOT": "kept"}


def test_without_run_session_secrets_drops_the_episode_tokens_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Environment Server keeps the secret that signs its episode tokens in its process environment, where a sandbox
    provider that passes that environment on would hand it to the code it runs."""
    # Empty, so the call below makes the secret, and the variable is restored after the test.
    monkeypatch.setenv(EPISODE_TOKEN_SECRET_ENV, "")
    secret = episode_token_secret()

    assert os.environ[EPISODE_TOKEN_SECRET_ENV] == secret
    assert EPISODE_TOKEN_SECRET_ENV not in without_run_session_secrets(os.environ)
    assert secret not in without_run_session_secrets(os.environ).values()
