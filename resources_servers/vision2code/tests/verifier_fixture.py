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
"""Offline fixture for rubric aggregation; server/renderer behavior has separate tests."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, JsonValue

from nemo_gym.verification import VerifierFixture
from resources_servers.vision2code.evaluation import RubricName, aggregate_rating, rating_to_reward


class RubricRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: RubricName
    parsed: dict[str, JsonValue]
    inspection: dict[str, JsonValue]


class RubricVerifier:
    def verify(self, body: RubricRequest) -> float:
        """Exercise the production weighted score, caps, and reward normalization."""
        result = aggregate_rating(body.parsed, dataset_name=body.dataset, candidate_inspection=body.inspection)
        return rating_to_reward(result["final_rating_0_to_5"])


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=RubricVerifier,
    request_model=RubricRequest,
    cases_path=Path(__file__).with_name("verifier_cases.jsonl"),
)
