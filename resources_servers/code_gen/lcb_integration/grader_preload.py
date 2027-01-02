# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Limit numerical libraries in the forkserver before importing the grader and NumPy."""

import os

from nemo_gym.sandbox import cpu_cap_env


os.environ.update(cpu_cap_env(1))
