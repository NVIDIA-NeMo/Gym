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
"""Invented public fixture data; no private checkout, credential or network access."""

import json
from pathlib import Path


SOURCE = Path(__file__).parent / "fixtures/replay"
DATA = SOURCE / "assets/ngc-recorded-context"
TASK = json.loads((SOURCE / "tasks/ExampleProject/pif_029.json").read_text())
PARAMS = TASK["responses_create_params"]
RUNTIME = json.loads((DATA / "runtime.json").read_text())
BUNDLE = json.loads((DATA / "bundle.json").read_text()) | {"runtime": RUNTIME}
PROBE = RUNTIME["probe_script"]
