# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A probe agent whose module takes a long time to import.

The worker imports the agent before it installs its stop handler, so a stop that lands during this
import finds a worker with no handler and no episode: the case "stopped before the run starts",
whatever the time NOOA itself takes to import.
"""

import time


time.sleep(30)

from nooa_bench.gym import ShellAgent as SlowImportAgent  # noqa: E402, F401
