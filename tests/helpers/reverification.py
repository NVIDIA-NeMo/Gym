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
"""The real saved-row payload builder shared by core and component contract tests."""

from nemo_gym.eval.rollout_reverification import InputRolloutPair, _build_verify_payload


def build_reverification_payload(*, input_row: dict[str, object], saved_row: dict[str, object]) -> dict[str, object]:
    """Build a verifier request without exposing evaluation internals as a runtime API."""
    return _build_verify_payload(InputRolloutPair(input=input_row, rollout=saved_row))
