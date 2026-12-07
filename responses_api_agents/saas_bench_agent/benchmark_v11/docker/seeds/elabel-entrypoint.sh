#!/bin/bash
# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/docker/seeds/elabel-entrypoint.sh; license Apache-2.0.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SQL Server aborts with "Invalid mapping of address ... reserved address space"
# when the soft stack limit is unlimited (legacy VA layout). Cap it, then hand
# off to the image's all-in-one entrypoint.
ulimit -s 8192 || true
exec /entrypoint-aio.sh
