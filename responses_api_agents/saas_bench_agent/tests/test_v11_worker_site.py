# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The worker must select the browser policy exported by its bound runtime."""

import os
import sys
from types import ModuleType

import pytest

from responses_api_agents.saas_bench_agent.v11_worker import execute


@pytest.mark.parametrize("purpose", ["evaluation", "grpo"])
def test_worker_uses_bound_browser_policy_and_diagnostics(tmp_path, monkeypatch, purpose):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    environment = ModuleType("saas_bench.grpo_environment")
    bindings = []
    environment.bind_environment = bindings.append
    chrome = ModuleType("saas_bench.chrome_startup")
    chrome.POLICY = "published-policy-sentinel"
    worker_name = "training_worker" if purpose == "grpo" else "worker"
    worker = ModuleType(f"saas_bench.wrapper.{worker_name}")

    def check(config):
        if purpose == "grpo":
            environment.bind_environment(config)
        assert bindings == [config]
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
            "purpose": purpose,
            "token_profile": "legacy",
        }
    )
    assert result["status"] == "completed"
