# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from resources_servers.math_with_judge.tests.sandbox_fixtures import TEST_VERIFIER_ACCESS
from resources_servers.math_with_judge.tests.sandbox_fixtures import math_verifier_session as math_verifier_session
from resources_servers.opencode_multimodal_benchmarks.tests import tool_adapter_checks


@pytest.mark.usefixtures("math_verifier_session")
class TestAdapter(tool_adapter_checks.AdapterChecks):
    component = "math_tool_rewards"
    parent = "math_with_judge"
    invalid_fields = {"question": [], "expected_answer": {}}

    def verifier_fields(self) -> dict:
        return {"ng_sandbox_access": TEST_VERIFIER_ACCESS}
