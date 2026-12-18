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

"""Run the UserSim environment server on the model_identity benchmark's prepared spec."""

import os
from pathlib import Path

from benchmarks.model_identity.prepare import DATA
from environment_servers.nemo_user_sim.app import UserSimEnvironmentServer
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint


SPEC_ENV_VAR = "USERSIM_IDENTITY_DISCLOSURE_SPEC"
# Written by prepare.py next to the prepared rows; it holds the expected identity.
SPEC_PATH = DATA.with_suffix(".spec.yaml")


def use_prepared_spec(spec_path: Path = SPEC_PATH) -> None:
    """Point UserSim at the prepared spec, replacing any exported value."""
    if not spec_path.is_file():
        raise FileNotFoundError(f"Prepared identity spec not found: {spec_path}. Run `gym eval prepare` first.")
    os.environ[SPEC_ENV_VAR] = str(spec_path)


if __name__ == "__main__":
    use_prepared_spec()
    UserSimEnvironmentServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    use_prepared_spec()
    app = UserSimEnvironmentServer.run_webserver()  # noqa: F401
