#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Stand-in for the generated step verifier: it writes the two keys the step's min_reward gates.
echo '{"core_pass_rate": 1.0, "strict_pass_rate": 0.5}' > /logs/verifier/reward.json
