# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker must select the browser policy exported by its bound runtime."""

import os
import sys
from types import ModuleType

from responses_api_agents.saas_bench_agent.v11_worker import execute


def test_worker_uses_bound_browser_policy_and_diagnostics(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    environment = ModuleType("saas_bench.grpo_environment")
    environment.bind_environment = lambda config: {}
    chrome = ModuleType("saas_bench.chrome_startup")
    chrome.POLICY = "published-policy-sentinel"
    worker = ModuleType("saas_bench.wrapper.worker")

    def check(config):
        assert os.environ["SAAS_CHROME_STARTUP_POLICY"] == chrome.POLICY
        assert os.environ["SAAS_CHROME_DIAGNOSTIC_DIR"] == str(tmp_path / "chrome-startup")
        assert os.environ["SAAS_CHROME_LOCAL_ROOT"] == "/tmp"
        return {"status": "completed"}

    worker.execute = check
    for name, module in [(environment.__name__, environment), (chrome.__name__, chrome), (worker.__name__, worker)]:
        monkeypatch.setitem(sys.modules, name, module)
    result = execute(
        {
            "output": str(tmp_path),
            "endpoint": "http://127.0.0.1:1/v1",
            "purpose": "evaluation",
            "token_profile": "legacy",
        }
    )
    assert result["status"] == "completed"
