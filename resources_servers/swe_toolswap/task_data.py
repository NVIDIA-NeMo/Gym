# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-data schema for the swe_toolswap resources server.

A swe_toolswap row is a row of one of the six SWE datasets it mixes into (one entry and config each), so its task
fields are that dataset's: ``TaskData`` takes any of their schemas, and Pydantic picks the one the row's fields match
best. The tool-swap part of the row, ``responses_create_params`` with ``metadata.toolswap``, is framework-owned and
not part of ``TaskData``; ``scripts/validate_rows.py`` checks it.
"""

from resources_servers.r2e_gym.task_data import TaskData as R2EGymTaskData
from resources_servers.scale_swe.task_data import TaskData as ScaleSWETaskData
from resources_servers.swe_rebench.task_data import TaskData as SWERebenchTaskData
from resources_servers.swemer_oml.task_data import TaskData as SwemerOmlTaskData
from resources_servers.swemer_v1.task_data import TaskData as SwemerV1TaskData
from resources_servers.swemer_v2.task_data import TaskData as SwemerV2TaskData


TaskData = (
    R2EGymTaskData | SwemerV1TaskData | SwemerV2TaskData | SwemerOmlTaskData | SWERebenchTaskData | ScaleSWETaskData
)
