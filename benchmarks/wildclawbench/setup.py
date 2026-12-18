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
"""Provision the original pinned benchmark dependency, not a second integration checkout."""

import argparse
import os
import subprocess
from pathlib import Path

from responses_api_agents.wildclawbench_agent.data import source_pin, verify_source


def provision_source(destination: Path) -> None:
    pin = source_pin()
    if not destination.exists():
        env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
        subprocess.run(["git", "clone", "--no-checkout", pin["repository"], str(destination)], env=env, check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", pin["revision"]], env=env, check=True)
    verify_source(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    provision_source(args.source.absolute())
