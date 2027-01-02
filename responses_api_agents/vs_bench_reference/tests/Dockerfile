# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.10.19-slim-bookworm@sha256:23f63358922e79a794f71be8f3723c84e5ccca9638af3f74456dc73d6184499e
COPY requirements.lock /tmp/vs-bench-requirements.lock
RUN python -m pip install --disable-pip-version-check --no-cache-dir --require-hashes -r /tmp/vs-bench-requirements.lock
COPY author /opt/vs-bench/author
WORKDIR /tmp
