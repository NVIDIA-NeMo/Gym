# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Public messages for BrowseComp search sessions."""

from pydantic import ConfigDict, JsonValue

from nemo_gym.server_runtime import (
    BaseRunRequest,
    BaseSeedSessionRequest,
    BaseSeedSessionResponse,
    BaseVerifyRequest,
    BaseVerifyResponse,
)
from resources_servers.opencode_search.task_data import TaskData


class SearchRunRequest(BaseRunRequest):
    # The agent forwards the whole dataset row, so tolerate columns we do not model.
    model_config = ConfigDict(extra="allow")

    question: str
    ground_truth: str


class SearchSeedSessionRequest(BaseSeedSessionRequest):
    model_config = ConfigDict(extra="allow")


class SearchTaskSeed(TaskData, BaseSeedSessionRequest):
    """The task_data an episode seed must carry: verify grades with its question and ground_truth."""


class SearchSeedSessionResponse(BaseSeedSessionResponse):
    sandbox_handle: str
    sandbox_descriptor: dict[str, JsonValue]


class SearchVerifyRequest(SearchRunRequest, BaseVerifyRequest):
    pass


class SearchVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")

    extracted_final_answer: str
    final_text: str
    judge_parsed: bool
    judge_attempts: int
    judge_time_taken: float
    # True when the reward is not a measurement of the answer: the session was lost before verify,
    # or the judge gave no verdict with unparseable_verdict_policy "mask" (reward 0). Also true when the rollout ran
    # out of budget rather than answering wrongly; that row keeps its judged reward. Gym's aggregate metrics leave
    # masked rows out of the quality scores. Only the judge's missing verdict under "mask" also sets
    # instance_config.mask_sample, where NeMo RL reads the training mask, whatever the ending; a lost session's and a
    # budget ending's own masks do not, so training keeps their rewards (_training_mask).
    mask_sample: bool = False
    # Whether grading reached a result: the judge's verdict, or the empty answer that needs none.
    # False for a lost session, a judge that gave no verdict and an episode scored 0 for its plugin log.
    evaluation_completed: bool
