# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
ARG CAD_IMAGE
FROM node:24.15.0-bookworm-slim AS plugins
WORKDIR /build/opencode
COPY --from=pluginsource package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund

FROM debian:bullseye-slim AS plugin-archive
COPY --from=plugins /build/opencode /build/opencode
RUN tar -C /build/opencode --sort=name --mtime=@1792627200 --owner=0 --group=0 --numeric-owner \
        --mode=u+rwX,go+rX,go-w --hard-dereference --format=gnu -cf - package.json package-lock.json node_modules \
        | gzip -n -9 > /opencode-1.17.11-plugin-dependencies.tar.gz \
 && echo "77b03eba45c8d7fe3d0a58bfc215f6fb99a1db4dd18a7e3d91fd29981fddafb1  /opencode-1.17.11-plugin-dependencies.tar.gz" | sha256sum -c -

FROM ${CAD_IMAGE} AS opencode
ENV PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/tmp/.cache
ADD --checksum=sha256:6aefcbbb7f04cdb4642be5208ddbfabb3c3d274f816bf42bff72eea5c244dca2 https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-x64.tar.gz /tmp/opencode.tar.gz
RUN tar xzf /tmp/opencode.tar.gz -C /usr/local/bin opencode && rm /tmp/opencode.tar.gz \
 && test "$(opencode --version)" = "1.17.11" \
 && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git procps ripgrep tmux && rm -rf /var/lib/apt/lists/*
COPY --from=plugin-archive /opencode-1.17.11-plugin-dependencies.tar.gz /opt/opencode/opencode-1.17.11-plugin-dependencies.tar.gz

FROM ${CAD_IMAGE} AS verifier
COPY --from=ghcr.io/astral-sh/uv:0.11.16 /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock /opt/scorer-src/
RUN cd /opt/scorer-src && UV_PROJECT_ENVIRONMENT=/opt/scorer uv sync --frozen --no-dev --no-install-project --python /usr/local/bin/python3.12
