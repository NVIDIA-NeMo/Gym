# syntax=docker/dockerfile:1.7
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# HLE-Diamond reference sandbox images, linux/amd64: upstream's Python 3.11.16 environment
# (centerforaisafety/hle docs/evaluation-with-tools.md, section 2) plus at most one harness per target.
# The default target carries the pinned OpenCode binary, installed exactly as ../offline_science_image
# does; the opencode2, codex and pi targets carry OpenCode 2, Codex and Pi; the bare target carries no
# harness. Nothing else: no SageMath, Lean, Z3, RDKit, OCR or chess engines, which that protocol forbids.
FROM ghcr.io/astral-sh/uv:0.12.7@sha256:95f2aa1fe59274951cfe9b0cbc7972e879ff1004bc8945d130a32eb0dbd85945 AS uv
FROM python:3.11.16-slim-bookworm@sha256:a36c24f9cbdf4fd0f52d67f0823eeac19c2028c637cecc392d97f980d4fec56b AS base

ARG DEBIAN_SNAPSHOT=20260916T000000Z
RUN rm -f /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources && \
    printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm main\ndeb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/%s/ bookworm-security main\n' "$DEBIAN_SNAPSHOT" "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg \
    OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_SHARE=1 OPENCODE_DISABLE_MODELS_FETCH=true

# Build-time downloads only; curl and xz never reach the runtime image.
FROM base AS fetch
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils && \
    rm -rf /var/lib/apt/lists/*

# The OpenCode binary, pinned to the same release and checksum as ../offline_science_image.
FROM fetch AS opencode-binary
RUN curl -fL --retry 3 https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-x64.tar.gz -o /tmp/opencode.tar.gz && \
    tar -xzf /tmp/opencode.tar.gz -C /usr/local/bin opencode && rm /tmp/opencode.tar.gz && \
    echo '0254a429cd0e6cf0ba53fc01672cf98e4a8dc728f7fa94be88f1e4b3645e6ded  /usr/local/bin/opencode' | sha256sum -c - && \
    chmod 0755 /usr/local/bin/opencode

# Node, pinned to the same release and checksum as ../offline_science_image. It runs npm in the build stages
# below; only the codex and pi targets copy it into their image.
FROM fetch AS node
RUN curl -fL --retry 3 https://nodejs.org/dist/v22.23.2/node-v22.23.2-linux-x64.tar.xz -o /tmp/node.tar.xz && \
    echo 'd60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307  /tmp/node.tar.xz' | sha256sum -c - && \
    mkdir /opt/node && tar -xf /tmp/node.tar.xz -C /opt/node --strip-components=1 && rm /tmp/node.tar.xz
ENV PATH=/opt/node/bin:$PATH

# OpenCode's preinstalled plugin dependency (@opencode-ai/plugin), resolved offline from the same lock as
# ../offline_science_image/opencode so the sandbox never fetches it.
FROM node AS opencode-dependencies
COPY opencode/package.json opencode/package-lock.json /root/.config/opencode/
RUN cd /root/.config/opencode && npm ci --ignore-scripts --omit=dev --no-audit --no-fund

# Upstream's pinned requirements (requirements-tools.txt, verbatim) through a hashed resolution of their
# transitive closure (requirements.lock, see README.md). Installed into the image's own Python 3.11.16.
FROM base AS python-tools
COPY --from=uv /uv /opt/uv
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN --mount=type=cache,target=/root/.cache/uv \
    /opt/uv --no-config pip install --system --require-hashes -r /opt/image-provenance/requirements.lock && \
    /opt/uv --no-config pip check --system

# OpenCode 2 variant (build with --target opencode2): the same environment with the OpenCode 2 release binary
# that opencode_agent pins (runtime.py, OPENCODE_V2_VERSION and its x64-baseline tarball digest), at its own
# path so the preset names it explicitly. The installed binary is checked against the digest the preset
# passes as sandbox_executable_sha256. OpenCode 2 needs no preinstalled plugin directory.
FROM fetch AS opencode2-binary
RUN curl -fL --retry 3 https://github.com/anomalyco/opencode/releases/download/v2.3.2/opencode-linux-x64-baseline.tar.gz -o /tmp/opencode2.tar.gz && \
    echo '563b5d663637226b6e3bb4bb6803281bc39b0d2cd88db06d674b6420aab009b0  /tmp/opencode2.tar.gz' | sha256sum -c - && \
    mkdir /tmp/opencode2 && tar --no-same-owner -xzf /tmp/opencode2.tar.gz -C /tmp/opencode2 opencode && \
    install -m 0755 /tmp/opencode2/opencode /usr/local/bin/opencode-2.3.2 && rm -rf /tmp/opencode2 /tmp/opencode2.tar.gz && \
    echo 'e6543f6e5c39c40971ba38afd1819ac852c29ac735b5a89065d3d148d47f27ad  /usr/local/bin/opencode-2.3.2' | sha256sum -c -

FROM base AS opencode2
RUN apt-get update && apt-get install -y --no-install-recommends ripgrep && \
    rm -rf /var/lib/apt/lists/*
COPY --from=opencode2-binary /usr/local/bin/opencode-2.3.2 /usr/local/bin/opencode-2.3.2
COPY --from=python-tools /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-tools /usr/local/bin /usr/local/bin
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN test "$(python --version)" = 'Python 3.11.16' && \
    test "$(opencode-2.3.2 --version)" = 'opencode v2.3.2' && \
    pip freeze > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt
USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]

# Codex variant (build with --target codex): the same environment with the Codex CLI release codex_agent pins,
# from the lock in codex/ (npm ci, no install scripts; the CLI's binary comes as a platform package). Laid out
# as codex_agent's sandbox_runtime_dir expects, /opt/codex-runtime/{node,codex}, with Node off PATH.
FROM node AS codex-runtime
COPY codex/package.json codex/package-lock.json /opt/codex-runtime/codex/
RUN cd /opt/codex-runtime/codex && npm ci --ignore-scripts --omit=dev --no-audit --no-fund && \
    cp -a /opt/node /opt/codex-runtime/node

FROM base AS codex
COPY --from=codex-runtime /opt/codex-runtime /opt/codex-runtime
COPY --from=python-tools /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-tools /usr/local/bin /usr/local/bin
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN test "$(python --version)" = 'Python 3.11.16' && \
    test "$(/opt/codex-runtime/node/bin/node /opt/codex-runtime/codex/node_modules/@openai/codex/bin/codex.js --version)" = 'codex-cli 0.144.4' && \
    pip freeze > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt
USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]

# Harness-free variant (build with --target bare): upstream's Python environment and nothing else, for a
# harness whose runtime the Agent Server uploads into the sandbox (hermes_agent, openclaw_agent).
FROM base AS bare
COPY --from=python-tools /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-tools /usr/local/bin /usr/local/bin
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN test "$(python --version)" = 'Python 3.11.16' && \
    pip freeze > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt
USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]

# Pi variant (build with --target pi): the same upstream Python environment with Pi instead of OpenCode. Pi
# runs on Node, so this target carries a private Node under /opt/node (not on PATH; pi_agent calls it by
# absolute path, sandbox_runtime_dir /opt). The lock is ../../pi_sandboxed_agent/offline_science_image's, byte
# for byte, and Node is the release pinned above.
FROM node AS pi-runtime
COPY pi/package.json pi/package-lock.json /opt/pi/
RUN cd /opt/pi && npm ci --ignore-scripts --omit=dev --no-audit --no-fund

FROM base AS pi
COPY --from=pi-runtime /opt/node /opt/node
COPY --from=pi-runtime /opt/pi /opt/pi
COPY --from=python-tools /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-tools /usr/local/bin /usr/local/bin
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN test "$(python --version)" = 'Python 3.11.16' && \
    test "$(/opt/node/bin/node /opt/pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js --version)" = '1.5.2' && \
    pip freeze > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt
USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]

# The OpenCode image: the last stage, so a build without --target produces it.
FROM base AS runtime
# ripgrep backs OpenCode's glob/grep tools; without it OpenCode tries to download rg, which the
# reference network policy forbids. The only Debian package added to the base image.
RUN apt-get update && apt-get install -y --no-install-recommends ripgrep && \
    rm -rf /var/lib/apt/lists/*
COPY --from=opencode-binary /usr/local/bin/opencode /usr/local/bin/opencode
COPY --from=opencode-dependencies /root/.config/opencode /root/.config/opencode
COPY --from=python-tools /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-tools /usr/local/bin /usr/local/bin
COPY requirements-tools.txt requirements.lock /opt/image-provenance/
RUN test "$(python --version)" = 'Python 3.11.16' && \
    test "$(opencode --version)" = '1.17.11' && \
    pip freeze > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt

USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]
