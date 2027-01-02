# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract checks for the Nucleo benchmark's task.toml and the instruction rendered for each target."""

import tomllib
from pathlib import Path

import pytest

from nemo_gym.data.tasks.harbor.parameterized import read_rows, render_template_folder


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> dict[str, Path]:
    """{task_id: rendered task folder} for every row, rendered by Gym's own template renderer."""
    root = render_template_folder(NUCLEO_DIR, tmp_path_factory.mktemp("nucleo") / "rendered")
    return {row.task_id: root / row.task_id for row in read_rows(NUCLEO_DIR)}


@pytest.fixture(scope="module")
def task_toml() -> dict:
    return tomllib.loads((NUCLEO_DIR / "task.toml").read_text())


def test_every_task_renders_an_instruction_for_its_own_target(rendered):
    rows = {row.task_id: row.task_data for row in read_rows(NUCLEO_DIR)}
    assert len(rendered) == 32
    for task_id, folder in rendered.items():
        text = (folder / "instruction.md").read_text()
        data = rows[task_id]
        assert f"Target label (the benchmark's name for it; never look it up): {data['target']}\n" in text
        assert f"Description: {data['description']}\n" in text
        assert f"leakage_cutoff: {data['cutoff']}." in text
        assert f"`/opt/nucleo_inputs/{data['target']}/README.md`" in text
        assert "{{" not in text and "}}" not in text


def test_instructions_differ_only_in_target_description_and_cutoff(rendered):
    rows = {row.task_id: row.task_data for row in read_rows(NUCLEO_DIR)}
    normalized = set()
    for task_id, folder in rendered.items():
        data = rows[task_id]
        text = (folder / "instruction.md").read_text()
        # The target label also names the staged-input folder, so replace it everywhere, longest value first.
        for value, marker in (
            (data["description"], "<DESCRIPTION>"),
            (data["cutoff"], "<CUTOFF>"),
            (data["target"], "<T>"),
        ):
            text = text.replace(value, marker)
        normalized.add(text)
    assert len(normalized) == 1


def test_instruction_does_not_reveal_the_reference_or_the_baselines(rendered):
    rows = {row.task_id: row.task_data for row in read_rows(NUCLEO_DIR)}
    for task_id, folder in rendered.items():
        text = (folder / "instruction.md").read_text()
        data = rows[task_id]
        for key in ("reference_path", "reference_sha256", "nucleo_commit"):
            assert data[key] not in text, (task_id, key)
        for key in ("fleet_tm", "fleet_lddt", "postcasp_tm", "postcasp_lddt"):
            shown = str(data[key])
            assert len(shown) < 5 or shown not in text, (task_id, key)
        for word in ("benchmark/data", "groundtruth", "reference structure of"):
            assert word not in text, (task_id, word)


def test_instruction_names_the_bundle_that_task_toml_collects(rendered, task_toml):
    (artifact,) = task_toml["artifacts"]
    assert artifact == "/workspace/run/bundle"
    run_dir = artifact.removesuffix("/bundle")
    for folder in rendered.values():
        text = (folder / "instruction.md").read_text()
        assert f"Output directory (out_dir, $RUN): {run_dir}\n" in text
        assert "`$RUN/bundle/expert/rank_01.pdb` to `rank_05.pdb`" in text
        assert "`$RUN/bundle/base/`" in text


def test_instruction_states_the_agent_time_budget(rendered, task_toml):
    hours = task_toml["agent"]["timeout_sec"] / 3600
    assert hours == int(hours)
    for folder in rendered.values():
        assert f"cut off after {int(hours)} hours of wall-clock time" in (folder / "instruction.md").read_text()


def test_instruction_says_the_sandbox_has_no_scheduler(rendered):
    for folder in rendered.values():
        text = (folder / "instruction.md").read_text()
        assert "no job scheduler" in text and "`bsub`" in text


def test_rendered_task_name_is_per_task_and_keeps_the_org(rendered):
    for task_id, folder in rendered.items():
        rendered_toml = tomllib.loads((folder / "task.toml").read_text())
        assert rendered_toml["task"]["name"] == f"nemo-gym/{task_id}"


def test_task_toml_runs_one_gpu_and_verifies_in_a_separate_sandbox(task_toml):
    environment = task_toml["environment"]
    assert environment["gpus"] == 1
    assert environment["workdir"] == "/workspace"
    assert environment["mcp_servers"] == []
    verifier = task_toml["verifier"]
    assert verifier["environment_mode"] == "separate"
    # The separate sandbox is CPU-only: no GPU is requested for the scorer.
    assert "gpus" not in task_toml["verifier"]["environment"]
    assert verifier["timeout_sec"] > 0
