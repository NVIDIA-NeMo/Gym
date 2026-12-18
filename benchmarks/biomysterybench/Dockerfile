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
ARG UBUNTU_VERSION=24.04
ARG PY_VERSION=3.12
ARG KERNEL_ENV_PATH=/opt/envs/bmb

FROM ubuntu:${UBUNTU_VERSION}

ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive

SHELL ["/bin/bash", "-c"]

ENV PYTHONUNBUFFERED=1 PYTHONPATH=""

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked,id=apt-cache-${TARGETARCH} \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked,id=apt-lists-${TARGETARCH} \
    apt-get update -y && \
    apt-get install -y --no-install-recommends \
        asciinema \
        ca-certificates \
        curl \
        git \
        python3 \
        python3-venv \
        python3-pip \
        ripgrep \
        tmux \
        wget

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV MAMBA_ROOT_PREFIX=/root/.mamba
COPY --from=mambaorg/micromamba:latest /usr/bin/micromamba /bin/
RUN micromamba config set repodata_use_zst true  ## Enable faster downloads

ARG KERNEL_ENV_PATH
ARG PY_VERSION
##
# See https://huggingface.co/datasets/Anthropic/BioMysteryBench-full/discussions/5#6a2874c38bd704ff625d0781 for dependencies.
#
# Generate/update lockfile using:
#  uvx conda-lock lock --micromamba -p linux-64 -p linux-aarch64 \
#   -f bio.yaml -f graphics.yaml -f py.yaml -f r.yaml -f runtime.yaml \
#   --lockfile env.lock --without-cuda
#
RUN --mount=type=cache,target=/root/.mamba/pkgs,sharing=locked,id=mamba-cache-${TARGETARCH} \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked,id=uv-cache-${TARGETARCH} \
    --mount=type=bind,source=conda-envs,target=/conda-envs \
    micromamba create -p "${KERNEL_ENV_PATH}" "python=${PY_VERSION}" pip -c conda-forge -y && \
    uvx conda-lock install --micromamba -p "${KERNEL_ENV_PATH}" /conda-envs/env.lock && \
    micromamba clean -ay

## Setup PATH to environment bin
ENV PATH="${KERNEL_ENV_PATH}/bin:${PATH}" LD_LIBRARY_PATH="${KERNEL_ENV_PATH}/lib:${LD_LIBRARY_PATH}"

WORKDIR /app
VOLUME ["/app"]
