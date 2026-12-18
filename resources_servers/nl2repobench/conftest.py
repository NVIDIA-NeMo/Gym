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

# `data/cache/source/` is a gitignored local checkout of upstream NL2RepoBench task sources (used
# by prepare.py), not test code - it has its own test_*.py files with unresolved local imports
# (e.g. `from logging_config import get_logger`) that pytest otherwise tries to collect and fails
# to import when `gym env test` runs pytest from this directory.
collect_ignore_glob = ["data/**"]
