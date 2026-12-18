# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pydantic import Field

from aviary.envs.gsm8k import CalculatorEnv, GSM8kDataset, GSM8kDatasetSplit
from resources_servers.aviary.app import AviaryResourcesServer


class GSM8kResourcesServer(AviaryResourcesServer[CalculatorEnv, GSM8kDataset]):
    ray_enabled = False
    dataset: GSM8kDataset = Field(default_factory=lambda: GSM8kDataset(GSM8kDatasetSplit.train))


if __name__ == "__main__":
    GSM8kResourcesServer.run_webserver()
