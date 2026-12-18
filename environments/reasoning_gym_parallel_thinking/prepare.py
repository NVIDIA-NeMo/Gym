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
"""Deprecated entry point for ``langgraph_parallel_thinking_reasoning_gym.prepare``."""

import logging

from environments.langgraph_parallel_thinking_reasoning_gym.prepare import main


logger = logging.getLogger(__name__)


if __name__ == "__main__":
    logger.warning(
        "`environments/reasoning_gym_parallel_thinking/prepare.py` is deprecated; "
        "use `environments/langgraph_parallel_thinking_reasoning_gym/prepare.py`."
    )
    main()
