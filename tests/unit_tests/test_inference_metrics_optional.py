# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import builtins
import subprocess
import sys
import textwrap

import pytest

import nemo_gym.inference_metrics as metrics_module
from nemo_gym.inference_metrics import InferenceMetricsConfig, collect_inference_metrics


def test_rollout_import_and_disabled_metrics_without_prometheus() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""\
                import asyncio
                import builtins

                original_import = builtins.__import__

                def without_prometheus(name, *args, **kwargs):
                    if name.split('.')[0] == 'prometheus_client':
                        raise ModuleNotFoundError('Prometheus is not installed', name=name)
                    return original_import(name, *args, **kwargs)

                builtins.__import__ = without_prometheus
                from nemo_gym.rollouts.rollout_collection import SharedRolloutCollectionConfig
                from nemo_gym.inference_metrics import InferenceMetricsConfig, collect_inference_metrics

                async def main():
                    async with collect_inference_metrics(InferenceMetricsConfig()):
                        print('Rollouts imported; disabled metrics do not require Prometheus')

                asyncio.run(main())
                """),
        ],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "disabled metrics do not require Prometheus" in result.stdout


async def test_enabled_metrics_missing_extra_fails_before_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    original_import = builtins.__import__

    def without_prometheus(name, *args, **kwargs):
        if name.split(".")[0] == "prometheus_client":
            raise ModuleNotFoundError("Prometheus is not installed", name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_prometheus)
    monkeypatch.setattr(metrics_module, "get_exporters", lambda: [object()])
    config = InferenceMetricsConfig(enabled=True, endpoints={"engine": "http://localhost:8000/metrics"})
    with pytest.raises(ImportError, match="uv sync --extra inference-metrics"):
        async with collect_inference_metrics(config):
            pytest.fail("Collection must not start without the required extra")
