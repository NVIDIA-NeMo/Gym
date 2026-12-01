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
"""General helpers shared across nemo_gym: paths, decorators, text, process information, progress bars, deadlines, and
import compatibility."""

# Public API
from typing import TYPE_CHECKING

from nemo_gym._public_api import lazy_exports


if TYPE_CHECKING:
    from nemo_gym.utils.deadlines import monotonic_timeout
    from nemo_gym.utils.egress_allow_list import (
        EgressAllowList,
        egress_allow_policy,
        load_egress_allow_list,
    )
    from nemo_gym.utils.exception_inspection import bounded_text, explicit_causes
    from nemo_gym.utils.gym_commit import installed_gym_commit
    from nemo_gym.utils.http_deadline import get_within_deadline
    from nemo_gym.utils.network_policy import reachable_host
    from nemo_gym.utils.path_utils import (
        aggregation_sources_path_for,
        failures_path_for,
        materialized_path_for,
        resubmit_offset_path_for,
    )
    from nemo_gym.utils.server_process import (
        IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME,
        IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME,
        is_nemo_gym_fastapi_entrypoint,
        is_nemo_gym_fastapi_worker,
    )


# What code outside the library, such as servers, imports from this package. Each name's submodule loads
# on first use. Code inside nemo_gym imports the submodules directly.
_PUBLIC_API = {
    "EgressAllowList": "egress_allow_list",
    "IS_NEMO_GYM_FASTAPI_ENTRYPOINT_KEY_NAME": "server_process",
    "IS_NEMO_GYM_FASTAPI_WORKER_KEY_NAME": "server_process",
    "aggregation_sources_path_for": "path_utils",
    "bounded_text": "exception_inspection",
    "egress_allow_policy": "egress_allow_list",
    "explicit_causes": "exception_inspection",
    "failures_path_for": "path_utils",
    "get_within_deadline": "http_deadline",
    "installed_gym_commit": "gym_commit",
    "is_nemo_gym_fastapi_entrypoint": "server_process",
    "is_nemo_gym_fastapi_worker": "server_process",
    "load_egress_allow_list": "egress_allow_list",
    "materialized_path_for": "path_utils",
    "monotonic_timeout": "deadlines",
    "reachable_host": "network_policy",
    "resubmit_offset_path_for": "path_utils",
}
__getattr__, __dir__ = lazy_exports(__name__, _PUBLIC_API)
__all__ = sorted(_PUBLIC_API)
