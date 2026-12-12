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
"""Whether this process is a Gym server worker, and the environment variables that tell it.

The main server process sets these variables before uvicorn starts its workers, so each worker knows its role and the entrypoint it serves.
"""

import sys
from os import environ, getenv

from nemo_gym.config.global_config import NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME, NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME


def _has_injected_global_config_env() -> bool:
    return (
        getenv(NEMO_GYM_CONFIG_DICT_ENV_VAR_NAME) is not None
        or getenv(NEMO_GYM_CONFIG_DICT_FILE_ENV_VAR_NAME) is not None
    )


# These environment variables are the ONLY environment variables that Gym uses. Please do not set these, they are only used here to pass information
# from main proc to child procs under FastAPI/uvicorn parallelism
IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME = "IS_NEMO_GYM_FASTAPI_WORKER"
IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME = "IS_NEMO_GYM_FASTAPI_ENTRYPOINT"
NEMO_GYM_FASTAPI_NUM_WORKERS = "NEMO_GYM_FASTAPI_NUM_WORKERS"
NEMO_GYM_SERVER_RUN_STATE_DIR_ENV_VAR_NAME = "NEMO_GYM_SERVER_RUN_STATE_DIR"


def is_nemo_gym_fastapi_worker() -> bool:  # pragma: no cover
    return getenv(IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME) == "1"


def set_is_nemo_gym_fastapi_worker() -> None:  # pragma: no cover
    environ[IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME] = "1"


def is_nemo_gym_fastapi_entrypoint(file: str) -> bool:
    """Whether the module calling this, defined in `file`, is the entrypoint this worker serves.

    uvicorn starts each worker with the spawn method.
    Spawn first re-runs the parent's main script under the name `__mp_main__`,
    and only then does uvicorn import the entrypoint by module name and serve its `app`.
    Gym starts a server by running its entrypoint as the main script, so the `__mp_main__` copy is that same file.
    This returns False for that copy.
    Otherwise each worker would build the server twice:
    once in the copy, which nothing serves, before uvicorn's health check starts answering,
    and once for the app it serves.
    """
    if sys._getframe(1).f_globals.get("__name__") == "__mp_main__":
        return False
    return is_nemo_gym_fastapi_worker() and file.endswith(getenv(IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME))


def set_is_nemo_gym_fastapi_entrypoint(file: str) -> None:  # pragma: no cover
    environ[IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME] = file


def get_nemo_gym_fastapi_num_workers() -> int:  # pragma: no cover
    return int(getenv(NEMO_GYM_FASTAPI_NUM_WORKERS, "1"))


def set_nemo_gym_fastapi_num_workers(num_workers: int) -> None:  # pragma: no cover
    environ[NEMO_GYM_FASTAPI_NUM_WORKERS] = str(num_workers)


def get_nemo_gym_server_run_state_dir() -> str | None:
    return getenv(NEMO_GYM_SERVER_RUN_STATE_DIR_ENV_VAR_NAME)


def set_nemo_gym_server_run_state_dir(path: str | None) -> None:
    if path is None:
        environ.pop(NEMO_GYM_SERVER_RUN_STATE_DIR_ENV_VAR_NAME, None)
    else:
        environ[NEMO_GYM_SERVER_RUN_STATE_DIR_ENV_VAR_NAME] = path
