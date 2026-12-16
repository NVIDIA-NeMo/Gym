# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG MATHARENA_IMAGE
FROM ${MATHARENA_IMAGE}

ARG CODEX_VERSION=0.144.4
COPY responses_api_agents/codex_agent/install_codex_runtime.sh /tmp/install_codex_runtime.sh
RUN bash /tmp/install_codex_runtime.sh /opt/codex-runtime "${CODEX_VERSION}" && rm /tmp/install_codex_runtime.sh
