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
#
# The workspace an OfficeEnv episode lends a sandboxed harness: a shell, Python with data libraries,
# and curl for the episode's file API (README.md in the workspace). Pi's installer also needs bash,
# tar, gzip and sha256sum, and network access to nodejs.org and npm when the session starts.
#
#   docker build -t officeenv-sandbox:pilot resources_servers/officeenv_sandbox/sandbox
FROM python:3.12-slim-bookworm@sha256:6a0e06f5ba0b373d051aabd3fffb9b873f27f9a2a3a14bcbe37dee6f0e3bbc70

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl gzip tar \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pandas==2.2.3 openpyxl==3.1.5

WORKDIR /workspace
