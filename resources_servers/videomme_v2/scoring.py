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

"""Re-exports of the shared answer parsing and fixed-cohort accuracy (video_mcqa)."""

from resources_servers.video_mcqa.scoring import (
    AccuracySummary as AccuracySummary,
)
from resources_servers.video_mcqa.scoring import (
    AnswerPolicy as AnswerPolicy,
)
from resources_servers.video_mcqa.scoring import (
    Failure as Failure,
)
from resources_servers.video_mcqa.scoring import (
    Outcome as Outcome,
)
from resources_servers.video_mcqa.scoring import (
    QuestionScore as QuestionScore,
)
from resources_servers.video_mcqa.scoring import (
    aggregate_scores as aggregate_scores,
)
from resources_servers.video_mcqa.scoring import (
    grade_answer as grade_answer,
)
