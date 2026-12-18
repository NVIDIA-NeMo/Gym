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

"""Re-exports of the shared video MCQA task contract (video_mcqa)."""

from resources_servers.video_mcqa.task import (
    LABELS as LABELS,
)
from resources_servers.video_mcqa.task import (
    InputText as InputText,
)
from resources_servers.video_mcqa.task import (
    InputVideo as InputVideo,
)
from resources_servers.video_mcqa.task import (
    PreparedTask as PreparedTask,
)
from resources_servers.video_mcqa.task import (
    ResponsesCreateParams as ResponsesCreateParams,
)
from resources_servers.video_mcqa.task import (
    Setting as Setting,
)
from resources_servers.video_mcqa.task import (
    UserMessage as UserMessage,
)
from resources_servers.video_mcqa.task import (
    VerifierMetadata as VerifierMetadata,
)
from resources_servers.video_mcqa.task import (
    VideoQuestion as VideoQuestion,
)
from resources_servers.video_mcqa.task import (
    prepare_agentic as prepare_agentic,
)
from resources_servers.video_mcqa.task import (
    prepare_single_turn as prepare_single_turn,
)
