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
"""Registers the scripted fake provider under ``critpt_fake`` so config-driven tests can select it by name."""

from nemo_gym.sandbox import list_providers, register_provider
from resources_servers.critpt_custom_grader.tests.support import ScriptedProvider


if ScriptedProvider.name not in list_providers():
    register_provider(ScriptedProvider.name, ScriptedProvider)
