#!/usr/bin/env python3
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
"""Print the repo's required test coverage threshold (whole percent).

pyproject.toml's [tool.coverage.report] fail_under is the single source of truth for this
number. CI workflows call this instead of hardcoding the threshold, so there is exactly one
place to change it. See unit-tests.yml and full-test-suite.yml.
"""

import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    fail_under = pyproject["tool"]["coverage"]["report"]["fail_under"]
    # Preserve the fractional part (e.g. 95.9) instead of truncating to an int, while printing
    # whole-number thresholds (e.g. 96.0) without a trailing ".0".
    print(int(fail_under) if fail_under == int(fail_under) else fail_under)


if __name__ == "__main__":
    main()
