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

"""The error a Harbor task raises when it cannot be loaded or its records cannot be read.

HarborTaskError is defined apart from the loader so that the record readers, which the loader
imports, can raise it without importing the loader back. task.py imports it, so discover_tasks
still catches a record failure as a task failure.
"""


class HarborTaskError(ValueError):
    """The folder is not a runnable Harbor task."""
