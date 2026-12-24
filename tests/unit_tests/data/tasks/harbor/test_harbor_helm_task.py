# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import pytest

from nemo_gym.data.tasks.harbor.errors import HarborTaskError
from nemo_gym.data.tasks.harbor.task import load_task


KWARGS = """
[environment.kwargs]
chart_path = "chart"
main_selector = "app.kubernetes.io/component=main"
main_container = "main"
values_files = ["task.values.yaml"]
helm_timeout = "600s"
"""


def write_helm_task(root: Path, *, kwargs: str = KWARGS, extra: str = "") -> Path:
    """A task in the shape of a Harbor fork's Kubernetes task: a chart under environment/, no image."""
    (root / "environment" / "chart").mkdir(parents=True)
    (root / "environment" / "chart" / "Chart.yaml").write_text("apiVersion: v2\nname: t\nversion: 0.1.0\n")
    (root / "environment" / "task.values.yaml").write_text("{}\n")
    (root / "task.toml").write_text(
        f'schema_version = "1.3"\n[task]\nname = "org/t"\n{extra}\n[environment]\n{kwargs}'
    )
    (root / "instruction.md").write_text("Fix the service.\n")
    (root / "tests").mkdir()
    (root / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    return root


def test_a_chart_task_loads_with_its_helm_settings(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        task = load_task(write_helm_task(tmp_path / "t"))
    assert task.helm is not None and task.image is None and task.needs_sandbox
    assert (task.helm.main_selector, task.helm.helm_timeout, task.helm.namespace) == (
        "app.kubernetes.io/component=main",
        "600s",
        "default",
    )
    assert "unknown key" not in caplog.text


def test_kwargs_without_a_chart_are_ignored_out_loud(tmp_path, caplog):
    folder = write_helm_task(tmp_path / "t")
    (folder / "environment" / "chart" / "Chart.yaml").unlink()
    (folder / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    with caplog.at_level(logging.WARNING):
        task = load_task(folder)
    assert task.helm is None
    assert "ignoring [environment.kwargs]" in caplog.text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: (f / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n"), "cannot also declare"),
        (lambda f: (f / "environment" / "task.values.yaml").unlink(), "values file 'task.values.yaml'"),
    ],
)
def test_a_chart_task_with_a_conflicting_file_is_refused(tmp_path, change, message):
    folder = write_helm_task(tmp_path / "t")
    change(folder)
    with pytest.raises(HarborTaskError, match=message):
        load_task(folder)


@pytest.mark.parametrize(
    ("kwargs", "extra", "message"),
    [
        (KWARGS + 'load_images = ["app:dev"]\n', "", "load_images is not supported"),
        (KWARGS + 'launcher = "kind"\n', "", "launcher"),
        (KWARGS.replace('"task.values.yaml"', '"../task.toml"'), "", "not a file under environment/"),
        (KWARGS, '[verifier]\nenvironment_mode = "separate"\n', "shared verifier"),
    ],
)
def test_a_chart_task_with_settings_k3s_box_cannot_run_is_refused(tmp_path, kwargs, extra, message):
    with pytest.raises(HarborTaskError, match=message):
        load_task(write_helm_task(tmp_path / "t", kwargs=kwargs, extra=extra))
