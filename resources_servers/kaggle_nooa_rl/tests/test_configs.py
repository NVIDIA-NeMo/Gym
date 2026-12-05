# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from omegaconf import OmegaConf


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_grader_reads_anchors_json_unless_configured() -> None:
    server = OmegaConf.load(CONFIGS / "kaggle_nooa_rl.yaml").kaggle_nooa_rl.resources_servers.kaggle_nooa_rl
    assert server.anchors_file == "anchors.json"
