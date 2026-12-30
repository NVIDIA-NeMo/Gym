# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Inspect worker: the code that runs beside ``inspect_ai`` and an eval's package.

It runs in its own Python environment, apart from Gym's, so it imports only the standard library, ``inspect_ai``
and the modules in this folder. ``precheck`` is standard library only and is also imported by the environment
server.
"""
