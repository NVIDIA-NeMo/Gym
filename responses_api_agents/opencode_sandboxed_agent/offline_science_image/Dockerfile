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
# OpenCode and offline scientific tools, linux/amd64.
FROM ghcr.io/astral-sh/uv:0.12.7@sha256:95f2aa1fe59274951cfe9b0cbc7972e879ff1004bc8945d130a32eb0dbd85945 AS uv
FROM mambaorg/micromamba:2.9.0@sha256:5681ae3caa12844c41d31e1d70f636fbaba31b01bdfd1b5b521742d7e490614d AS micromamba
FROM python:3.13.14-bookworm@sha256:7a6b87c02e1f4d6bb572e379235cbbdd7892add0572442c9b0b860a3f5aa9857 AS base

ARG DEBIAN_SNAPSHOT=20260916T000000Z
RUN rm -f /etc/apt/sources.list /etc/apt/sources.list.d/debian.sources && \
    printf 'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/%s/ bookworm main\ndeb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/%s/ bookworm-security main\n' "$DEBIAN_SNAPSHOT" "$DEBIAN_SNAPSHOT" > /etc/apt/sources.list && \
    apt-get update && apt-get install -y --no-install-recommends \
      bash git curl ripgrep build-essential gfortran cmake pkg-config zstd \
      libgmp-dev libmpfr-dev libmpc-dev libgl1 libglib2.0-0 libsndfile1 \
      libgeos-dev libglpk-dev poppler-utils tesseract-ocr && \
    rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
ENV UV_SYSTEM_PYTHON=1 UV_COMPILE_BYTECODE=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    MAMBA_ROOT_PREFIX=/opt/mamba \
    OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_SHARE=1 OPENCODE_DISABLE_MODELS_FETCH=true

FROM base AS sage
COPY sage-linux-64.lock /opt/image-provenance/sage-linux-64.lock
RUN micromamba create -y -p /opt/sage -f /opt/image-provenance/sage-linux-64.lock && \
    micromamba clean --all --yes

FROM base AS lean
# Mathlib v4.34.0 and the exact Lean toolchain required by its lean-toolchain file.
ARG MATHLIB_COMMIT=5ed2965256430c3649e86755f9576b54eca72435
RUN curl -fL --retry 3 https://github.com/leanprover/lean4/releases/download/v4.34.0/lean-4.34.0-linux.tar.zst -o /tmp/lean.tar.zst && \
    echo 'caaa98356098c85dc0fcbbd28e1ec66f39eb6551829972b752ff20e1286b646b  /tmp/lean.tar.zst' | sha256sum -c - && \
    mkdir -p /opt/lean && tar --zstd -xf /tmp/lean.tar.zst -C /opt/lean --strip-components=1 && \
    rm /tmp/lean.tar.zst
ENV PATH=/opt/lean/bin:$PATH
RUN git init /opt/mathlib && cd /opt/mathlib && \
    git remote add origin https://github.com/leanprover-community/mathlib4.git && \
    git fetch --depth 1 origin "$MATHLIB_COMMIT" && git checkout --detach FETCH_HEAD && \
    test "$(cat lean-toolchain)" = 'leanprover/lean4:v4.34.0' && \
    lake exe cache get && \
    mkdir -p /opt/image-provenance && \
    git rev-parse HEAD > /opt/image-provenance/mathlib-commit.txt && \
    cp lean-toolchain lake-manifest.json /opt/image-provenance/ && \
    rm -rf /root/.cache/mathlib
RUN --network=none cd /opt/mathlib && lake build Mathlib

FROM base AS python-tools
COPY requirements.in requirements.lock exclusions.txt /opt/image-provenance/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv --no-config pip install --system --require-hashes --excludes /opt/image-provenance/exclusions.txt --torch-backend cpu -r /opt/image-provenance/requirements.lock && \
    python -c 'import importlib.metadata as m; import meteorjson, orjson; assert orjson.dumps is meteorjson.dumps; assert not any(d.metadata["Name"].lower() == "orjson" for d in m.distributions())'

FROM base AS opencode-dependencies
RUN curl -fL --retry 3 https://nodejs.org/dist/v22.23.2/node-v22.23.2-linux-x64.tar.xz -o /tmp/node.tar.xz && \
    echo 'd60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307  /tmp/node.tar.xz' | sha256sum -c - && \
    mkdir /opt/node && tar -xf /tmp/node.tar.xz -C /opt/node --strip-components=1 && rm /tmp/node.tar.xz
ENV PATH=/opt/node/bin:$PATH
COPY opencode/package.json opencode/package-lock.json /root/.config/opencode/
RUN cd /root/.config/opencode && npm ci --ignore-scripts --omit=dev --no-audit --no-fund

FROM base AS runtime
COPY --from=opencode-dependencies /root/.config/opencode /root/.config/opencode
COPY --from=sage /opt/sage /opt/sage
COPY --from=lean /opt/lean /opt/lean
COPY --from=lean /opt/mathlib /opt/mathlib
COPY --from=lean /opt/image-provenance/ /opt/image-provenance/
COPY --from=python-tools /usr/local /usr/local
COPY requirements.in requirements.lock exclusions.txt sage-environment.yaml sage-linux-64.lock /opt/image-provenance/
ENV PATH=/opt/lean/bin:$PATH
# Sage's environment is separate; ordinary python/python3 keep the scientific stack.
RUN printf '#!/bin/sh\nif [ "$1" = "-python" ]; then\n    shift\n    exec micromamba run -p /opt/sage python "$@"\nfi\nexec micromamba run -p /opt/sage sage "$@"\n' > /usr/local/bin/sage && \
    chmod 0755 /usr/local/bin/sage && \
    mkdir -p /opt/mamba /root/.astropy/config && \
    printf '[utils.iers.iers]\nauto_download = False\n' > /root/.astropy/config/astropy.cfg

RUN curl -fL --retry 3 https://github.com/anomalyco/opencode/releases/download/v1.17.11/opencode-linux-x64.tar.gz -o /tmp/opencode.tar.gz && \
    tar -xzf /tmp/opencode.tar.gz -C /usr/local/bin opencode && rm /tmp/opencode.tar.gz && \
    echo '0254a429cd0e6cf0ba53fc01672cf98e4a8dc728f7fa94be88f1e4b3645e6ded  /usr/local/bin/opencode' | sha256sum -c - && \
    chmod 0755 /usr/local/bin/opencode
COPY tools.md /opt/science/README.md
RUN uv pip freeze --system > /opt/image-provenance/python-installed.txt && \
    dpkg-query -W > /opt/image-provenance/debian-installed.txt

USER root
WORKDIR /workspace
CMD ["sleep", "infinity"]
