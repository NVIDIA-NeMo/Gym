# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml


def test_webfetch_plugin(tmp_path):
    # OpenCode embeds Bun; Bun's runtime resolves the pinned HTML conversion dependencies.
    runtime = os.environ.get("GYM_TEST_JS_RUNTIME") or shutil.which("bun")
    if not runtime:
        pytest.skip("Bun (or OpenCode with BUN_BE_BUN=1) is required")
    root = Path(__file__).resolve().parents[3]
    for name in ("web_filter", "search_cache"):
        config = yaml.safe_load((root / f"benchmarks/opencode_multimodal_benchmarks/agentx/{name}.yaml").read_text())
        for path, content in config["visual_agent"]["responses_api_agents"]["opencode_agent"]["sandbox_config"][
            "files"
        ].items():
            destination = tmp_path / Path(path).relative_to("/opt/nemo-gym")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content)
    result = subprocess.run(
        [runtime, str(Path(__file__).with_name("agentx_webfetch_cache_checks.mjs")), str(tmp_path)],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "webfetch checks passed" in result.stdout
