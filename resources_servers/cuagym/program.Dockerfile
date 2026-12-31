# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM python:3.13.14-slim-trixie
# requests matches this component's uv.lock. Other dataset imports are standard-library modules.
RUN pip install --no-cache-dir requests==2.34.2 certifi==2026.11.20 \
    charset-normalizer==3.5.3 idna==3.20 urllib3==2.8.0
WORKDIR /tmp
USER 65532
