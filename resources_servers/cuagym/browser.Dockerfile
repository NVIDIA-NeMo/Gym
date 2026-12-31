# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Build from the repository root. Supply a public Gym image pinned by digest.
ARG GYM_IMAGE
FROM ${GYM_IMAGE}
USER root
COPY pyproject.toml uv.lock README.md LICENSE /opt/gym/
COPY nemo_gym /opt/gym/nemo_gym
COPY resources_servers/cuagym/*.py resources_servers/cuagym/pyproject.toml resources_servers/cuagym/uv.lock /opt/gym/resources_servers/cuagym/
WORKDIR /opt/gym
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/cuagym-browsers
RUN uv sync --locked --project resources_servers/cuagym \
    && uv run --locked --project resources_servers/cuagym playwright install --with-deps chromium \
    && chmod -R a+rX /opt/cuagym-browsers \
    && apt-get update && apt-get install -y --no-install-recommends xvfb xauth \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/gym/resources_servers/cuagym/.venv/bin:${PATH}" \
    PYTHONPATH=/opt/gym \
    HOME=/tmp/cuagym-home
USER 65532
ENTRYPOINT ["python3", "-m", "resources_servers.cuagym.browser_runtime"]
