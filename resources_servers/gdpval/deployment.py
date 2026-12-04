# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDPVal grading settings used by the multistage driver and its persisted run identity."""

from collections.abc import Mapping
from typing import Any


def logical_resources_config(global_config: Mapping[str, Any], published: Mapping[str, Any]) -> Mapping[str, Any]:
    """Recover the original settings of a Resources endpoint after workspace placement.

    Grading and provider settings now live at the owner. Address and dataset settings still belong to the
    published endpoint. The driver's persisted fingerprint must describe the original logical deployment.
    """
    ref = published.get("workspace_environment")
    if not ref:
        return published
    owner = global_config[ref["name"]]["environment_servers"]["gdpval"]
    deployment_fields = {"host", "port", "resources_name", "name"}
    return {
        **{key: value for key, value in owner.items() if key not in deployment_fields},
        **{key: value for key, value in published.items() if key != "workspace_environment"},
    }
