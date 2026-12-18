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
"""Exercise the real launcher proxy with the options passed by the PR actor."""

import importlib.util
from pathlib import Path

import requests
import requests_mock


def test_launcher_options_forward_role_header(tmp_path):
    source = Path(__file__).parents[1] / "benchmark_v11/saas_bench/wrapper/launcher_proxy.py"
    spec = importlib.util.spec_from_file_location("site_launcher_proxy", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    proxy = module.LauncherProxy(
        "http://upstream.invalid/v1",
        tmp_path / "calls.jsonl",
        request_headers={"x-saas-wrapper-role": "launcher"},
        request_timeout_s=180,
    ).start()
    try:
        with requests_mock.Mocker(real_http=True) as mock:
            route = mock.post("http://upstream.invalid/v1/chat/completions", json={"id": "real-forward"})
            body = {
                "model": "policy",
                "messages": [{"role": "user", "content": "delegate"}],
                "tools": [{"type": "function", "function": {"name": module.TOOL}}],
            }
            response = requests.post(proxy.base_url + "/chat/completions", json=body, timeout=10)
            assert response.json() == {"id": "real-forward"}
            assert route.last_request.headers["x-saas-wrapper-role"] == "launcher"
            assert route.last_request.json()["tool_choice"]["function"]["name"] == module.TOOL
    finally:
        proxy.close()
